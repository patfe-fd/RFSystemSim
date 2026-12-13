# AC (small-signal) analysis mode — design note

Status: design for branch `feature/ac-mode`. Companion to the project docs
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
| `termination` | `[[Γ]]` | Bosma at block T |
| `attenuator`, `mismatch`, `splitter`, `circulator`, `coupler` | analytic constant S (same matrices as the envelope zone-1 model; coupler stays passive) | Bosma |
| `bandpass` | analytic LC-ladder `lc_bandpass_S(f)` — **no rational fit** | Bosma |
| `touchstone` | file data via scikit-rf: read, renormalise to `sim.z0`, linear interpolation in Re/Im through `skrf.Network.interpolate`; **no rational fit**. Exact at data points. Any `f` outside the data range raises `ValueError` (no extrapolation). | Bosma; slightly non-passive measured data (σ_max − 1 ≤ 1e-3) are accepted with negative noise eigenvalues clipped and a warning, beyond that `ACNotSupportedError` |
| `delay_line` | `S21 = S12 = g·e^(−j2πfτ)`, `g = 10^(−loss/20)` | Bosma (= `kT(1−g²)` per port) |
| `circulator` | `[[0, −i, t], [t, 0, −i], [−i, t, 0]]`: the isolation path carries 180° so that S is passive (σ_max = √(t² + ti + i²)) with the specified loss and isolation; if still active (loss 0 dB with finite isolation) S is scaled to σ_max = 1 with a warning. Same matrix in both modes. | Bosma |
| `radar_channel` | `S11 = Γ_tx`, `S22 = Γ_rx`, `S21 = Σ_targets A_i e^(−j2πf·2R_i/c) + c_coup e^(−j2πf τ_c)`, `S12 = 0`; amplitudes as in the envelope model (λ of the block frame `f0`); Doppler ignored | Bosma (global T) |
| `amplifier` | `S11`, `S12`, `S22` from parameters; `S21 = g·F′(0)` with `g = 10^(gain_db/20)` — the calibrated small-signal gain of the envelope model (F′(0) = 1 for linear/tanh/Rapp/cubic, `c₁` for poly). AM-PM and compression ignored. | NF: input-referred wave added to the incident wave at the core, `C₂₂ = kT₀(F−1)|S21|²`, others 0 (same model as transient) |
| `source` | one-port `[[Γs]]`; acts as excitation/reference port. Power, waveform, modulation and phase noise ignored. | Bosma at block T (`kT(1−|Γs|²)`) |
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

`sim.ports` is a list of port designators:

* the **id of a one-port `source` or `termination` block** (recommended) — the external
  port is the terminal between that block and the network; or
* the **id of a chain-end `record` block** (its `out` left open) — it acts as a one-port at its
  `in` terminal: Z0 reference for the network S-parameters, its `termination` Γ in the actual
  circuit (noise, NF, transfer), noiseless like an instrument input; or
* an **unconnected block port** `"blk.port"`.

There is no dedicated port block: the blocks that terminate the chain *are* the ports.
If `ports` is omitted, all one-port `source` and `termination` blocks and all chain-end
`record` blocks are used in netlist order. A mid-chain `record` is a transparent thru in AC
(S = [[0,1],[1,0]], noiseless) and cannot be a port.

### Outputs

* **Network S-parameters** `s[f, i, j]`: S-matrix of the network seen from the designated
  ports with reference impedance Z0 at every port, i.e. the port blocks are *replaced by
  matched Z0 reference ports* (their own Γ does not enter, as with a VNA). Computed with the
  port blocks kept in place but S set to 0: port j's block emits a unit wave (a dangling port
  gets a unit incident wave), and S_ij is the wave delivered to port i. Two port blocks wired
  directly give an ideal thru.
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
    excluded, and `F = N_out,total / N_out,input`. The actual source reflection Γs of the
    input port block is used, so NF depends on source mismatch.
    `result.nf_db_between(inp, out)` gives other pairs.
* **Export** `result.to_network()` → `skrf.Network(frequency, s, z0=sim.z0)`, port names set.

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
res.s                # (F, P, P) network S-parameters
res.to_network()     # skrf.Network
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
