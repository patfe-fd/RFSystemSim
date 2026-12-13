# Nonlinear / mixer / solver verification (Sections 5–6)

Scripts: t1_minihb.py, t2_twotone.py, t4_mixer.py, t5_solver.py (total runtime < 1 s).

| # | Claim | Result | Key numbers |
|---|---|---|---|
| 1a | Mini-HB per step (5.2) vs analytic polynomial (order 5) | PASS | DC, fund., H2, H3 to 1e-15 |
| 1b | Aliasing condition N >= 2 K N_NL + 1 | CORRECTION | necessary & sufficient: N = K(N_NL+1)+1 (K=3, N_NL=5 → 19 not 31). Non-polynomial F (tanh, Rapp) always alias slightly (Rapp, N=64: 3e-7) → choose N by doubling |
| 2 | Two-tone IM3/IM5 in zone 1 | PASS | IM3 −3.670313e-2, IM5 7.59375e-4; envelope vs passband (fc = 1 GHz) max diff 3e-13 |
| 3 | Describing function (K=1) = zone-1 mini-HB | PASS | 3e-14 |
| 4a | Mixer y_IF = g/2 a_RF conj(a_LO), RF above LO | PASS | 1e-13 vs passband multiply + LPF |
| 4b | RF below LO | CORRECTION | use y = g/2 conj(a_RF) a_LO for a positive-frequency IF frame (naive formula error 0.55) |
| 4c | Homodyne chirp frame | PASS + CONVENTION | delay-phase identity 2e-12; real mixer 4e-6. Complex beat sits at −S·τ → define IQ output as I − jQ (or conjugate) to get +S·τ |
| 5 | Wave interconnection & per-step equation (6.1/6.2) | PASS | Γ symmetric pairwise permutation; small signal vs closed-form mismatch cascade 1e-14; at 1.35 dB compression Newton vs fsolve 1e-12; warm-started Newton on NL ports ≤ 2 iterations |
| 6 | Non-holomorphic F needs real 2×2 Jacobian | PASS | Wirtinger pair [A+B, j(A−B)]; complex-only derivative converges but needs up to 5 iter instead of 2; HB Jacobian via FFT of F'(u)·cos/sin(mθ) matches FD to 7e-10 |

## Corrections to the concept

1. **AM-PM (5.1/5.2):** a real memoryless passband F evaluated on the fast-time grid produces exactly **zero AM-PM**. AM-PM must be applied as a complex describing function on the zone-1 envelope (or arise from memory). The statement "automatically gives AM-PM" is wrong.
2. **Aliasing bound:** N_min = K(N_NL+1)+1.
3. **Mixer for low-side RF:** conjugate the RF envelope instead of the LO.
4. **Homodyne IQ sign:** beat at −Sτ with y = g/2 a_RF a_LO*; define output as conj for positive beat frequency.

## Recommendations

- Blocks expose feedthrough, history, nonlinear in/out indices, f, Wirtinger Jacobian.
- Factor (I − ΓD) once per (fixed) frame; Newton on NL ports only (Schur complement).
- Batch per-step FFT with rfft along last axis.
- Force zone 0 real after each step for RF nodes.
