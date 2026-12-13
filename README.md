# envsim — envelope-domain simulation of transceiver front-ends

Python prototype of the concept *"Envelope-Domain Simulation of Transceiver Front-Ends"*:
complex envelopes per harmonic zone, power-wave interconnection with reflections,
exact first-order-hold recursion for rational linear blocks, per-step mini harmonic
balance for nonlinear blocks, multiple carrier frames and a chirp-following frame for FMCW.

```
pip install numpy scipy scikit-rf matplotlib plotly pytest   # plotly only for offline UI plots
python examples/run_examples.py        # runs all example netlists -> examples/out/*.png
python -m pytest tests                 # validation tests incl. AC mode (~12 s)
python -m envsim.ui                    # web UI on http://127.0.0.1:8765
```

## Layout

| Module | Content |
|---|---|
| `envsim/frames.py` | `Frame`: fixed / chirp (sawtooth) / baseband carrier, exact φ(t), f_c(t) |
| `envsim/blocks/base.py` | `Block` API (`feedthrough`, `history`, `nonlinear`, `jacobian`, `update`), `Param` schema, `SimContext` (noise helpers, 2kT/h convention) |
| `envsim/blocks/linear.py` | `PoleResidue`, exact FOH coefficients, `LinearBlock` (per-zone, time-varying poles in chirp frame), constant-S blocks, LC-ladder `bandpass`, `touchstone`, baseband `if_filter` |
| `envsim/fitting.py` | complex vector fitting with common poles, passivity check |
| `envsim/blocks/delay.py` | explicit delays with cubic Lagrange + exact carrier rotation: `delay_line`, `radar_channel` (targets, Doppler, coupling) |
| `envsim/blocks/nonlinear.py` | `amplifier`: mini-HB on real passband F (tanh, Rapp, cubic, poly), P1dB calibration, AM-PM as describing-function rotation, NF |
| `envsim/blocks/mixer.py` | switching `mixer` between frames (high/low side, homodyne IQ, LO leakage, RF compression) |
| `envsim/blocks/impedance.py` | `Impedance`: shared impedance model of `termination` and `source` (Γ, R + jX, series/parallel RLC, open, short), Γ(f), DC value, Γ(s) as `PoleResidue` |
| `envsim/blocks/probe.py` | `record`: pure measurement thru that marks a record point (forward/reverse waves, node voltage, own result data set) |
| `envsim/blocks/sources.py` | `source`: CW, two-tone, sweep, 16-QAM with internal impedance (`power_dbm` = available power); phase noise from an ℒ(f) table |
| `envsim/simulator.py` | per-step solve: LU of (I−ΓD), Schur complement on nonlinear ports, chord/Newton with real 2×2 Jacobians |
| `envsim/results.py`, `analysis.py` | spectra (tone-calibrated), PSD, range FFT, ACLR, AM-AM/AM-PM, JSON export |
| `envsim/ac.py` | AC small-signal mode: batched solve of (I−ΓS)a = s + Γn over a frequency sweep, network S-parameters, transfer functions, noise PSD, IEEE NF, `skrf.Network` export (design: `docs/ac_mode.md`) |
| `envsim/registry.py` | block catalog with JSON schemas (`catalog()`), `@register` for custom blocks |
| `envsim/ui/` | stdlib HTTP server + single-page UI (netlist editor, RF schematic, runs, Plotly plots); `static/symbols.js` holds the RF block symbols, signal-flow layout and wire router |

## Record blocks

A `record` block marks a stage whose data you want to inspect; each record becomes a
selectable data set in the results panel.

The record block is a **pure measurement thru** in both modes: ideal, noiseless, matched
(`S = [[0,1],[1,0]]` in every zone and in AC). It is the simulator's non-loading tap, like a
SPICE node voltage: no loss, no reflection, no noise, no RNG draws (verified bit-exact in
`tests/test_record.py`). An unconnected `out` ends into matched Z0 like any unconnected port.
Loading is the job of a `termination` block behind it (record → termination), e.g. an ADC input
as `rlc_parallel` 1 kΩ ‖ 2 pF, a scope input as `open`, a power meter as the default matched load;
the termination also emits its thermal noise, and its reflection reaches the upstream stage (e.g.
a standing wave with an amplifier's S22). In hardware you would tap with a directional coupler;
model that with `coupler` + a record at `cpl` if the instrument's own effect matters.

```json
{"id": "adc",    "type": "record",      "params": {"label": "IF ADC input", "quantity": "voltage"}},
{"id": "adc_in", "type": "termination", "params": {"z_mode": "rlc_parallel", "r": 1000.0, "c": 2e-12}}
```

| param | meaning |
|---|---|
| `label` | name in the results panel (empty = block id) |
| `quantity` | `waves`: forward a_in / reverse b_in power in dBm; `voltage`: node voltage √Z0·(a_in+b_in) in dBV rms |
| `waves` | `forward`, `reverse` or `both` (quantity = waves) |
| `z0` | reference impedance for the voltage (default 50 Ω) |
| `analysis` | `inherit` (netlist `range_fft` for baseband records, `aclr` for RF records), `none`, `range_fft`, `aclr` |

Python: `res.records`, `res.record("rec_rx", "forward", zone=1)`, `res.record_voltage("adc", zone=1)`.
`analyze()` returns `datasets`: the netlist probes (or the open chain ends if no probes are set)
followed by one data set per record block. The UI results panel switches between them, and
clicking a record block in the schematic selects its data. `meta.default_dataset` picks the data
set shown first. `examples/run_examples.py` writes one extra PNG per record block.
Examples: `fmcw_radar` (TX, RX, beat), `pa_two_tone` (forward + reflected at the PA output),
`heterodyne_rx` (IF ADC input voltage: record `adc` → termination `adc_in`, 1 kΩ ‖ 2 pF).

The former record parameters `termination`, `gamma_mag`, `gamma_phase_deg` (chain-end load) were
removed; a netlist that still sets them fails with a message pointing to record (thru) → termination.

## Impedance model (`termination`, `source`)

`termination` (load) and `source` (internal impedance) share one impedance model, selected by `z_mode`.
Waves stay normalised to the common real Z0 = 50 Ω; an impedance enters as Γ(f) = (Z − Z0)/(Z + Z0).
Invalid parameters raise a `ValueError` naming the block.

| `z_mode` | params | Z / Γ | DC (zone 0, baseband frames) |
|---|---|---|---|
| `gamma` (default) | `gamma_mag`, `gamma_phase_deg` | constant Γ (legacy behaviour) | Re Γ |
| `z` | `r`, `x` | constant R + jX; jX is frequency independent, i.e. exact at one frequency only — use an RLC mode for multi-zone or harmonic-balance work | Γ(R), X dropped |
| `rlc_series` | `r`, `l`, `c` | Z = R + sL + 1/(sC); empty `l` = no L, empty `c` = no C | series C → open |
| `rlc_parallel` | `r`, `l`, `c` | Y = 1/R + sC + 1/(sL); empty `l` = no L, empty `c` = no C, `r` = `"inf"` = no R | parallel L → short |
| `open`, `short` | — | Γ = +1 / −1 | Γ = +1 / −1 |

* **Envelope mode:** constant modes give a constant Γ per RF zone. RLC modes are a 1×1 pole-residue
  model of the rational Γ(s) per RF zone, so the exact FOH recursion applies (chirp frames included);
  a critically damped double pole is split by ±1e-6 (relative) with a warning (model error ~1e-12).
  Zone 0 and baseband frames use the real physical DC value.
* **Noise:** Bosma kT(1 − |Γ|²) at the block `temperature` (0 K honoured; empty = global). The envelope
  mode evaluates it at the zone centre k·f0 (white over the envelope band, same convention as
  `bandpass`/`touchstone`); AC evaluates it at every frequency. `open`/`short` are noiseless.
* **`port`** (int ≥ 1, optional): marks the block as a numbered AC port (see below).

### Source power: available power

`power_dbm` is the **available power** of the generator (power into a conjugate match of its internal
impedance, as in ADS). With source reflection Γs the emitted wave is |b_s|²/2 = P_avail·(1 − |Γs|²),
Γs evaluated at carrier + `offset_hz` (baseband frames: DC value). The default matched source
(Γs = 0) is unchanged (all examples bit-exact); sources with Γs ≠ 0 previously delivered `power_dbm`
into Z0 and now emit (1 − |Γs|²) less. An `open`/`short` source (|Γs| = 1) has no available power:
an active waveform raises an error (use `waveform` = `off`). In AC the source is its impedance only.

## Netlist format (shared by Python, examples and UI)

```json
{"name": "...",
 "sim": {"h": 5e-9, "n_steps": 4000, "K": 1, "noise": true, "seed": 7},
 "frames": [{"name": "main", "kind": "chirp", "f0": 76.5e9, "slope": 1e14, "t_ramp": 20e-6}],
 "blocks": [{"id": "lna", "type": "amplifier", "params": {"gain_db": 15, "nf_db": 6}}],
 "connections": [["chan.rx", "lna.in"]],
 "meta": {"analysis": "range_fft", "output": "iff.out", "probes": ["iff.out"]}}
```
Frame `bb` (baseband) always exists. Unconnected ports are terminated in Z0.

## AC (small-signal) mode
Same netlist, `"sim": {"mode": "ac", "f_start": 76e9, "f_stop": 78e9, "n_points": 201, "noise": true, "ports": ["src", "load"]}`
(or `"freqs": [...]`, `"sweep": "log"`). Without `mode` the envelope simulation runs as before.
```python
res = es.run_ac(net)            # or es.run_netlist(net)
res.s, res.to_network(), res.noise_psd, res.nf_db, res.transfer("lna.out", "src", "b")
```
Blocks provide `s_matrix(f, ctx)` and `noise_correlation(f, ctx)` (default: Bosma kT(I−SSᴴ) for passive blocks).
AC uses RMS power waves and single-sided noise PSD in W/Hz (matched load: kT); the envelope mode uses peak phasors
and E|n|² = 2kT/h, i.e. envelope power E|b|²/2 = PSD/h. Mixers (frequency-conversion AC) are not supported
yet and raise `ACNotSupportedError`. Details: `docs/ac_mode.md`.

**Ports.** External ports are one-port `source`/`termination` blocks (or unconnected `blk.port`), resolved as
1. `sim.ports` if given (block `port` numbers are then ignored with a warning);
2. else the blocks with a `port` number, in number order (duplicate numbers → error);
3. else all one-port `source`/`termination` blocks in netlist order (legacy default).

A `record` block is a thru and cannot be a port; use record → termination.

**Renormalised S-parameters.** `res.s` is referred to each port's own impedance Z_p(f) (power waves,
Kurokawa: a = (V + Z·I)/(2√Re Z), b = (V − Z*·I)/(2√Re Z)): computed in Z0 with the port blocks replaced by
matched Z0 references, then renormalised. Ports in legacy `gamma` mode and dangling `blk.port` ports stay
referred to Z0 (Γ is a load reflection, not a reference), so existing netlists give identical S. `open`/`short`
ports or Re Z ≤ 0 raise an error. `res.z_ports` (F × P), `res.s_z0` (same network in Z0), `res.port_labels`;
`res.to_network()` carries the per-port, frequency-dependent z0 (`s_def='power'`). The Smith chart shows each
S_ii in its port's own Z. NF follows IEEE with the input port's actual impedance at T0.
Example: `ac_lna_75ohm_ports` (75 Ω ports via `z_mode` `z`, `port` 1/2).

Note: the `circulator` isolation path now carries 180° (both modes) so the block is passive with the specified
loss/isolation; the former matrix was active for the defaults (σ_max = 1.022 → indefinite Bosma noise).

## Conventions (verified)
- Peak phasors in √W: available power |a|²/2; zone 0 real for RF nodes.
- Thermal noise per sample: E|n|² = 2kT/h; passive blocks C = (2kT/h)(I − SSᴴ) (Bosma).
- Phase noise: S_φ(f) = 2·10^(ℒ/10).
- Homodyne IQ output = conj(a_RF)·a_LO/|a_LO| → target beat at **+S·τ** with phase 2πf0τ − πSτ².
- Low-side mixing (f_RF < f_LO) conjugates the RF envelope.

## Corrections to the concept found during verification
1. AM-PM: a real memoryless F gives **zero** AM-PM → applied as a describing-function rotation on zone 1.
2. Mini-HB grid: N_min = K(N_NL+1)+1 (concept's 2K·N_NL+1 is conservative; non-polynomial F aliases slightly → choose N by doubling).
3. Noise variance has a factor 2: E|n|² = 2kT/h.
4. Zone 0 needs a real (conjugate-pair) model; complex fits break realness (1.2e-2 error).
5. FOH accuracy: error (2πΔf·h)²/12 at offset Δf → OSR ≥ 16–20 for wideband content (4–8 only near DC, e.g. chirp-frame beats).
6. β/γ need a Taylor branch for |qh| < 1e-2 (cancellation).
7. Delay extraction for fitting: use the physical delay or a bounded search, not minimum group delay; scipy AAA gives per-element and unstable spurious poles → complex VF with common poles.
8. Beat sign: naive a_RF·a_LO* puts the beat at −Sτ → define the IQ convention explicitly.

## Writing a custom block (UI picks it up automatically)
```python
from envsim import Block, Param, register
@register
class Limiter(Block):
    TYPE, CATEGORY, PORTS = "limiter", "nonlinear", ["in", "out"]
    PARAMS = [Param("a_max", "float", 0.1, "√W")]
    has_nonlinear = True
    def nonlinear(self, n, a):          # a: (batch, 2*Z)
        Z = self.ctx.Z; out = 0 * a
        r = abs(a[:, 1]); out[:, Z + 1] = a[:, 1] / (1 + (r / self.p["a_max"])**2) ** 0.5
        return out
```

## Schematic symbols
The UI draws every block as an RF block-diagram symbol (amplifier triangle, mixer ⊗ with LO from the top,
filters with crossed stop bands following `kind`, coupler with coupled/isolated ports on the bottom edge,
circulator, antennas for `radar_channel`, …), with named ports and the key parameters underneath.
Blocks are layered along the signal flow (output-like → input-like ports); long chains fold into rows that
alternate direction, so the RX path runs right to left. Unconnected ports are drawn dashed in amber (Z0).

A custom block can bring its own symbol via `SYMBOL` (otherwise it gets an N-port box):
```python
SYMBOL = {"body": ["M-18,-12 h36 v24 h-36 Z"],                 # SVG paths, cell ~60x52 around (0, 0)
          "ports": {"in": [[-30, 0], [-18, 0]], "out": [[30, 0], [18, 0]]},  # [outer point, lead end]
          "text": {"s": "Σ", "x": 0, "y": 0}}                   # optional, never mirrored
```

## Known limitations / next steps
- Time loop is pure Python/NumPy (~0.5 ms/step for the FMCW example) → Numba/C++ kernel for long chirp sequences.
- Linear models are fitted per zone over the envelope band; noise of passive blocks is taken frequency-flat over the envelope band.
- Not yet: load-dependent (X-parameter-like) amplifier, memory polynomials, frequency multiplier block, mixer spur tables, residue-perturbation passivity enforcement (currently uniform scaling).
