# Noise / phase-noise verification (Section 7, Section 8 step 5)

Scripts: t1_variance.py, t2_bosma.py, t3_active.py, t4_t5_phasenoise.py, t6_fmcw.py.

| # | Claim | Result | Key numbers |
|---|---|---|---|
| 1 | Noise sample variance "scaled by 1/h" | CORRECTION (factor 2) | peak phasors: E\|n\|² = 2kT/h (kT/h per I and Q). Passband reference ratio 1.0004; 7 MHz filtered noise delivers kTB within 0.7 % |
| 2 | Bosma C = kT(I − SSᴴ) | PASS with same factor | C = (2kT/h)(I − SSᴴ); use eigh + clip (Cholesky fails for lossless/singular). Thermal equilibrium: net port power < 0.3 % of kT/h (6 dB pad, lossy mismatched 2-port). Friis chain 7.703 vs 7.705 dB |
| 3a | Active block, matched NF | PASS | input noise wave E\|c\|² = 2kT0(F−1)/h; output density within 0.05 % |
| 3b | NFmin, Γopt, Rn | PASS | via series v / shunt i → c_a = (v+Z0 i)/(2√Z0), c_b = (v−Z0 i)/(2√Z0); core sees a1 − c_a, c_b adds to b1. NF vs Γs within 0.01 dB of classic formula (5 points) |
| 4 | LO phase noise from ℒ(f) | PASS | S_φ = 2·10^(ℒ/10); FFT shaping and random-walk generator (σ² = S_φ(f1) f1² (2π)² h / 2) both within ±0.45 dB, 10 kHz–50 MHz |
| 5 | Range correlation S_φ·4 sin²(πfτ) | PASS | τ = 5 ns: 16–53 dB suppression reproduced; τ = 1 µs within 0.7 dB |
| 6a | Chirp-frame delay formula (3.3) | PASS | 1e-3 vs passband |
| 6b | Beat sign | CONVENTION | with y = g/2 a_RF a_LO* the complex beat is at −Sτ with phase −(2πf0τ − πSτ²); real IF = (g/2) cos(2πSτt + 2πf0τ − πSτ²) as in concept |
| 6c | Range-FFT SNR | PASS | SNR = P_r T_c / (k T0 F) for complex IQ, rectangular window (7.98 vs 8.00 dB); real IF 3 dB lower |

## Recommendations
- Single helper for the 2kT/h convention.
- Add "noise PSD independent of h" to the step-size convergence test.
- Streaming phase-noise generator for the time loop.
- Fix the mixer IQ sign convention before the FMCW validation.
