# Linear / chirp-frame verification (Sections 3.3, 4.1–4.5)

Scripts t1–t6 (≈15 s total).

| # | Claim | Result | Key numbers |
|---|---|---|---|
| 1 | FOH α/β/γ recursion (4.4) | PASS | 3.6e-12 vs DOP853; feedthrough/history split exact (6e-17); \|α\|<1, correct DC for h = 1 ps … 1 ms |
| 2 | Fixed-carrier baseband equivalent (4.2) | PASS + caveat | exact at Δf = 0; at offset Δf the error is (2πΔf·h)²/12 (FOH) |
| 3 | Chirp frame, time-varying pole (4.3) | PASS | 2nd order vs passband: 2.1e-3 (h = 2 ns) → 9e-6 (0.125 ns); midpoint q 4× better than start-of-step q; analytic-split error 2.45e-3 ≈ bw/(2fc) |
| 4 | Chirp-frame delay + cubic Lagrange (3.3/4.5) | PASS | formula 5.9e-5 (reference floor); Lagrange 4th order: 9e-5 @ OSR 16, 5.6e-6 @ OSR 31; beat at −Sτ |
| 5 | Complex rational fitting (4.1) | PASS + caveats | complex VF, common poles, 1 ns delay extracted: 3e-9 with P = 4 (P = 20 without); passive (σmax 0.9966). Min-group-delay τ0 over-extracts — use physical delay or bounded 1-D search (996.8 ps). scipy AAA: per-element poles + 1–2 unstable spurious poles → only for initial poles |
| 6 | Zone 0 with complex-pole fit | FAIL as written | real 4-pole IF filter fitted on f ≥ 0: \|Im y\|/\|y\| = 1.2e-2 on real input; conjugate-pair model: exactly 0 |

## Corrections
1. β/γ via φ-functions with Taylor series for \|qh\| < 1e-2 (closed form: 4.5e-3 error at \|qh\| = 1e-7).
2. OSR: band-edge error ≈ 20 % @ OSR 4, 5 % @ 8, 1 % @ 18 → OSR ≥ 16–20 unless the envelope sits near DC (chirp-frame beats).
3. Beat sign −Sτ: document the IQ convention.
4. Delay extraction: physical delay or bounded search, never min group delay; 2τ0 for S22, none for S11 (per-element τ).
5. Fitting: complex VF with common poles; AAA only for starting poles; flip unstable poles, refit residues.
6. Zone 0: real (conjugate-pair) model, fitted on [−Δ, Δ] with H(−f) = H*(f).
