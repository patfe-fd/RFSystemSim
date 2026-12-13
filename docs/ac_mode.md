# AC (small-signal) analysis mode — design note

Status: design for branch `feature/ac-mode`; numbered ports and per-port reference
impedances added on `feature/port-impedance` (example `examples/ac_lna_75ohm_ports.json`). Companion to the project docs
`Envelope_Domain_Frontend_Simulation_Concept.md` (wave formulation, Γ interconnection,
noise in Section 7) and `Envelope_Domain_Verification_and_Prototype.md` (verified conventions).

AC mode is a linear, small-signal frequency sweep of **the same JSON netlist** that the
envelope (transient) simulator runs, with AC noise analysis. The envelope mode stays the
default: a netlist without `sim.mode` (or with `"mode": "transient"`) runs exactly as before.

## 1. Block API

Two optional methods on `envsim.Block`, plus a setup hook:

```python
def ac_setup(self, ctx: ACContext) -> None            # once per run, before port indexing
def s_matrix(self, f, ctx: ACContext) -> ndarray      # (F, P, P) complex
def noise_correlation(self, f, ctx: ACContext) -> ndarray   # (F, P, P) complex Hermitian, W/Hz
```

* `f` is a 1-D float array of **physical frequencies in Hz** at the block's ports. In v1
  (no frequency conversion) every port of the network sees the sweep frequency itself.
  Blocks whose frame is `baseband` interpret `f` as the baseband frequency and use their
  zone-0 model; all other blocks use their RF (zone ≥ 1) model evaluated at the absolute
  frequency. Chirp frames are irrelevant in AC (the sweep replaces the carrier).
* Port order is **identical to the time-domain model** (`block.ports`), and S is
  normalised to the common reference impedance Z0 of the netlist, `sim.z0` (default 50 Ω).
  Analytic blocks are defined in that Z0 by construction; Touchstone data are renormalised to
  it, and a Touchstone block whose `z0` parameter differs from `sim.z0` raises `ValueError`.
* `ctx` (`envsim.ac.ACContext`) carries `temperature` (global, K), `frames`, `frame(name)`
  and `z0`.

Defaults in `Block`:

* `s_matrix` raises `envsim.ac.ACNotSupportedError` (a `NotImplementedError`) naming the
  block type and id: *"block type 'X' (id 'y') does not support AC analysis (no s_matrix)"*.
  It never returns zeros.
* `noise_correlation` returns the **Bosma** correlation of a passive block,
  `C = k·T·(I − S·Sᴴ)`, with `T` = the block's `temperature` parameter if it is set
  (0 K allowed and honoured) else the global `sim.temperature`. If S is active
  (σ_max(S) > 1 + 1e-9 at any frequency) and the block does not override
  `noise_correlation`, an `ACNotSupportedError` is raised instead of producing a
  non-physical (indefinite) C. Blocks flagged `noise_passive = False` (noiseless in the
  envelope mode, e.g. `if_filter`, `bb_gain`) are noiseless in AC as well.
* Blocks that have no model for their frame kind (e.g. `if_filter` in an RF frame, `amplifier`
  in a baseband frame) return S = 0 exactly like the envelope mode, and add a warning to
  `result.warnings`.

## 2. Spectral convention (stated once, also in `envsim/ac.py`)

| | AC mode | Envelope (transient) mode |
|---|---|---|
| wave amplitude | **RMS** power waves, power = \|a\|² | **peak** phasors, power = \|a\|²/2 |
| noise | **single-sided PSD**, `C = E[n nᴴ]` in **W/Hz** | per-sample variance `E|n|² = 2kT/h` |
| matched load at T | `kT` W/Hz | `2kT/h` per sample |

Link: a wave with flat AC PSD `N` (W/Hz) over the envelope band `±1/(2h)` (bandwidth `1/h`)
has envelope-mode variance `E|b|² = 2·N/h`, i.e. average power `E|b|²/2 = N/h`.
Validation test 10 checks this numerically.

## 3. Per-block AC models

| Block | S(f) | Noise |
|---|---|---|
| `termination` | `[[Γ(f)]]` from the impedance model (`z_mode`: `gamma`, `z`, `rlc_series`, `rlc_parallel`, `open`, `short`; see README); baseband frame: real DC value | Bosma `kT(1−|Γ(f)|²)` at block T, every frequency; `open`/`short` noiseless |
| `attenuator`, `mismatch`, `splitter`, `circulator`, `coupler` | analytic constant S (same matrices as the envelope zone-1 model; coupler stays passive) | Bosma |
| `bandpass` | analytic LC-ladder `lc_bandpass_S(f)` — **no rational fit** | Bosma |
| `touchstone` | file data via scikit-rf: read, renormalise to `sim.z0`, linear interpolation in Re/Im through `skrf.Network.interpolate`; **no rational fit**. Exact at data points. Any `f` outside the data range raises `ValueError` (no extrapolation). | Bosma; slightly non-passive measured data (σ_max − 1 ≤ 1e-3) are accepted with negative noise eigenvalues clipped and a warning, beyond that `ACNotSupportedError` |
| `delay_line` | `S21 = S12 = g·e^(−j2πfτ)`, `g = 10^(−loss/20)` | Bosma (= `kT(1−g²)` per port) |
| `circulator` | `[[0, −i, t], [t, 0, −i], [−i, t, 0]]`: the isolation path carries 180° so that S is passive (σ_max = √(t² + ti + i²)) with the specified loss and isolation; if still active (loss 0 dB with finite isolation) S is scaled to σ_max = 1 with a warning. Same matrix in both modes. | Bosma |
| `radar_channel` | `S11 = Γ_tx`, `S22 = Γ_rx`, `S21 = Σ_targets A_i e^(−j2πf·2R_i/c) + c_coup e^(−j2πf τ_c)`, `S12 = 0`; amplitudes as in the envelope model (λ of the block frame `f0`); Doppler ignored | Bosma (global T) |
| `amplifier` | `S11`, `S12`, `S22` from parameters; `S21 = g·F′(0)` with `g = 10^(gain_db/20)` — the calibrated small-signal gain of the envelope model (F′(0) = 1 for linear/tanh/Rapp/cubic, `c₁` for poly). AM-PM and compression ignored. | NF: input-referred wave added to the incident wave at the core, `C₂₂ = kT₀(F−1)|S21|²`, others 0 (same model as transient) |
| `source` | one-port `[[Γs(f)]]` from the same impedance model: in AC the source is its internal impedance only. Power, waveform, modulation and phase noise ignored. | Bosma at block T (`kT(1−|Γs|²)`) |
| `record` | pure measurement thru `[[0, 1], [1, 0]]` (same as the envelope mode); not a port | noiseless |
| `if_filter` | `S21 = g·H_butter(j2πf)` (baseband), others 0 | noiseless (as in transient) |
| `bb_gain` | `S21 = g` (zone-0 model) | noiseless (as in transient) |
| `mixer` | **v1: raises** `ACNotSupportedError("... frequency-conversion AC not yet supported ...")` | — |

Unconnected ports are terminated in a noiseless Z0 load (as in the envelope mode).

Noise of delays in AC is the Bosma correlation of the full S at each frequency (coherent
sum of the paths, port-to-port correlation). The envelope mode approximates the lossy medium
by uncorrelated per-port noise with the *incoherent* path sum `1 − Σ|g_i|² − |Γ|²` and adds no
delay noise in baseband frames. Both agree for a single path (delay line) and to < 1e-4 kT for
realistic radar-channel amplitudes; AC is the physically consistent one.

## 4. Solver

Let `S(f)` be the block-diagonal stack of all block S-matrices (M ports in total) and `Γ`
the 0/1 connection matrix (`Γ[i, j] = 1` if port i is wired to port j). With block noise waves
`n` and an excitation `s` (wave injected into unconnected/reference ports):

```
b = S·a + n,   a = Γ·b + s   ⇒   (I − Γ·S)·a = s + Γ·n
```

solved for all frequencies at once with batched `np.linalg.solve` on `(F, M, M)` arrays.

### Ports (external ports)

A port designator is

* the **id of a one-port `source` or `termination` block** (recommended) — the external
  port is the terminal between that block and the network; or
* an **unconnected block port** `"blk.port"`.

There is no dedicated port block: the blocks that terminate the chain *are* the ports. The
port list is resolved in this order:

1. **`sim.ports`** (explicit list of designators). Blocks that also carry a `port` number
   keep working; their numbers are ignored with a warning.
2. **Numbered blocks**: `source`/`termination` blocks with the parameter `port` (int ≥ 1),
   in ascending number order (gaps allowed). The same number on two blocks raises
   `ValueError` naming both blocks.
3. **Legacy default**: all one-port `source` and `termination` blocks in netlist order.

A `record` block is a pure thru (S = [[0,1],[1,0]], noiseless) and cannot be a port; using
its id raises an error pointing to record (thru) → termination. A port block must be connected
to the network; a `"blk.port"` designator must be unconnected.

### Port reference impedances

Each port p has a reference impedance Z_p(f) (`result.z_ports`, (F, P) complex):

* the port block's own impedance Z(f) from its impedance model (`z`, `rlc_series`,
  `rlc_parallel`; baseband-frame block: its DC value at every frequency);
* **Z0** (`sim.z0`) for a port block in legacy `gamma` mode and for a dangling `"blk.port"`.
  A Γ is treated as a load reflection, not as a reference, so existing netlists give the
  same S as before.

`open`/`short` port blocks, non-finite Z or Re Z ≤ 0 at any sweep frequency raise
`ValueError` (power waves need Re Z > 0), naming the port, the block, its impedance and the
first offending frequency.

### Outputs

* **Network S-parameters** `s[f, i, j]`: S-matrix of the network seen from the designated
  ports, **referred to each port's own impedance Z_p(f)**. First computed in Z0 with the port
  blocks *replaced by matched Z0 reference ports* (kept in place with S set to 0: port j's
  block emits a unit wave, a dangling port gets a unit incident wave, and S_ij is the wave
  delivered to port i; two port blocks wired directly give an ideal thru). This Z0 result is
  `result.s_z0`. It is then renormalised to Z_p(f) with **power waves** (Kurokawa),

  ```
  a = (V + Z·I) / (2·√Re Z),   b = (V − Z*·I) / (2·√Re Z)
  ```

  With b = S·a in the real reference Z0 (diagonal z_old) and the new references z_new:

  ```
  P  = diag(z_old + z_new)  + diag(z_old − z_new)·S
  Q  = diag(z_old − z_new*) + diag(z_old + z_new*)·S
  S' = F·Q·P⁻¹·F⁻¹,   F = diag(1/√Re z_new)          (common factors cancel)
  ```

  (`envsim.ac.renormalize_power_waves`). If all Z_p = Z0 the renormalisation is skipped and
  `s` equals `s_z0` exactly. A port matched to its own block impedance thus shows S_ii = 0,
  as a VNA calibrated to that reference would.
* **Node waves / transfer functions** `result.transfer(ref, source, kind="a"|"b")`: wave at
  any port `"blk.port"` of the *actual* circuit (all Γ, including port blocks) when the
  block `source` emits a unit wave (`n_source = 1`, i.e. the source's generated wave,
  exactly like the envelope-mode source history term; for an unconnected `"blk.port"`
  source the unit wave is injected as the incident wave of that port). For a CW source with peak phasor A
  in the envelope mode the steady-state wave at `ref` is `A·transfer(ref, src)`.
* **Noise** (`sim.noise: true`):
  * `noise_psd[f, k]` — single-sided PSD (W/Hz) of the wave delivered by the network to
    port k, i.e. the wave `a` incident on the port block (for a `"blk.port"` port, the wave
    `b` leaving that port into its noiseless Z0 load), in the actual circuit with every
    block's noise at its own temperature, including the port block's own noise reflected
    back by the network.
  * `nf_db[f]` — IEEE noise figure between input port `nf_ports[0]` and output port
    `nf_ports[1]` (default: first and last port): the input port block's noise is evaluated
    at T₀ = 290 K regardless of its temperature, the output port block's own noise is
    excluded, and `F = N_out,total / N_out,input`. The actual impedance of the input port
    block (its Γs(f)) is used, so NF depends on source mismatch; it is unaffected by the
    S-parameter reference (`z_ports`). All other port blocks contribute their own thermal noise.
    `result.nf_db_between(inp, out)` gives other pairs.
* **Export** `result.to_network()` → `skrf.Network(frequency, s, z0=z_ports, s_def="power")`
  with per-port, frequency-dependent z0 and port names set; renormalising `s_z0` (z0 = Z0)
  with scikit-rf (`s_def="power"`) to `z_ports` reproduces `s`.
* **Plots** (`result.to_dict()`): the |S_ij| title lists each port's reference
  (`summary.port_refs`, e.g. `75 Ω`, `1 kΩ‖2 pF`, `Z0 = 50 Ω`); the Smith chart shows each
  S_ii referred to its port's own Z.

## 5. JSON interface

```json
"sim": {"mode": "ac",
        "f_start": 76e9, "f_stop": 78e9, "n_points": 201, "sweep": "lin",
        "noise": true,
        "ports": ["src", "load"],
        "nf_ports": ["src", "load"],
        "temperature": 290.0,
        "z0": 50.0}
```

* `freqs: [...]` (explicit list, Hz) replaces `f_start/f_stop/n_points/sweep`. Frequencies are
  sorted ascending and de-duplicated. `null` values (and empty lists) mean "default".
* `ports`: external ports, ids of one-port `source`/`termination` blocks or unconnected
  `"blk.port"`. Empty/omitted: `source`/`termination` blocks with a `port` number, in port
  order; else all of them (Section 4). Numbered ports need no `sim.ports`:

  ```json
  {"id": "src",  "type": "source",      "params": {"z_mode": "z", "r": 75.0, "port": 1}},
  {"id": "load", "type": "termination", "params": {"z_mode": "z", "r": 75.0, "port": 2}}
  ```
* `z0`: common reference impedance of the block S-matrices and of `gamma`-mode / dangling
  ports; numbered or listed port blocks with an impedance model use their own Z_p(f).
* `nf_ports` must be a two-element list `[input, output]` of AC ports.
* `sweep`: `"lin"` (default) or `"log"` (requires `f_start > 0`).
* Unknown keys are ignored by the transient config and vice versa, so one `sim` section
  may carry both; `mode` selects the analysis. The `sim` section is kept verbatim by
  `Circuit.to_dict()` (JSON round trip).

## 6. Python interface

```python
import envsim as es
res = es.run_ac(netlist_dict)        # or es.run_netlist(netlist_dict) with sim.mode = "ac"
res.frequency        # (F,) Hz
res.ports            # list of port designators
res.port_labels      # reference of each port, e.g. "75 Ω", "Z0 = 50 Ω"
res.z_ports          # (F, P) complex reference impedance of each port [Ω]
res.s                # (F, P, P) network S-parameters, referred to z_ports (power waves)
res.s_z0             # (F, P, P) the same network referred to Z0 at every port
res.to_network()     # skrf.Network, z0 = z_ports, s_def = "power"
res.noise_psd        # (F, P) W/Hz or None
res.nf_db            # (F,) dB or None
res.nf_db_between("src", "load")
res.transfer("lna.out", "src", kind="b")
res.to_dict()        # JSON-friendly summary + plots for the UI
```

`envsim.ac` also exports `ACConfig`, `ACContext`, `ACAnalysis` (the solver object) and
`ACNotSupportedError`.

## 7. Out of scope (v1)

Frequency-conversion AC (mixer; stretch goal), harmonic balance, PSS-AC, multi-tone,
cyclostationary noise, NFmin/Γopt/Rn device noise parameters (no block exposes them yet).
