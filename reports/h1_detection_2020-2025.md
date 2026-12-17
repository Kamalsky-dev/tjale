# H1 and detector benchmark — EGMS L2B 2020-2025

Generated 2026-12-15 19:58. Design fixed in PREREGISTRATION.md amendment A4 (committed before any detector was run).

- Baselines fitted per point before 2024-01-01; monitoring from then on.
- Injection: LOS velocity change Δv from a random t0; recall = alarm at or after t0. False alarms counted on the uninjected series, per 100 km-yr (km of segment × track).
- 95% CI: 2,000 paired resamples of 5 km blocks, thresholds recalibrated in each.
- Implementation note: the first run used CUSUM threshold grids ending at h = 30, where recall was still above 0.8, so the A4 operating point lay beyond the grid. The grids were widened (D2/D4 up to h = 1000, D1 up to 15) and the run repeated; the A4 rule is unchanged.

## H1: FA(B1) − FA(B2′), detector D2

**Verdict (A4 rule): mixed / no difference**

| region | target_recall | fa_a | fa_b | estimate | ci_low | ci_high | n_blocks | n_failed | n_series |
|---|---|---|---|---|---|---|---|---|---|
| west_sweden | 0.8 | 103 | 105 | -1.75 | -10.8 | 3.39 | 28 | 0 | 5383 |
| north_malmbanan | 0.8 | 10.5 | 11.5 | -1.05 | -3.05 | 4.29 | 23 | 0 | 2610 |

Positive differences mean B2′ (weather anomalies) has fewer false alarms.

## west_sweden

- Corridor points in region: 165,083; presumed stable: 59,119; qualifying segment-tracks: 5,383.

### Operating points (recall 0.8 at Δv = 10 mm/yr)

| baseline | detector | h | recall | fa_100km_yr | median_delay_days | n_series | km_yr | recall_dv5 | recall_dv10 | recall_dv20 | recall_dv40 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B1 | D1 | 5 | 0.801 | 81.7 | 216 | 5383 | 1.03e+03 | 0.496 | 0.801 | 0.97 | 1 |
| B1 | D2 | 76.2 | 0.802 | 103 | 276 | 5383 | 1.03e+03 | 0.608 | 0.802 | 0.957 | 0.999 |
| B1 | D4 | 78.6 | 0.802 | 97 | 276 | 5345 | 1.02e+03 | 0.613 | 0.802 | 0.957 | 0.999 |
| B2 | D1 | 4.9 | 0.803 | 94.6 | 216 | 5383 | 1.03e+03 | 0.517 | 0.803 | 0.975 | 1 |
| B2 | D2 | 75.1 | 0.804 | 112 | 276 | 5383 | 1.03e+03 | 0.612 | 0.804 | 0.958 | 0.999 |
| B2 | D4 | 78.6 | 0.804 | 101 | 276 | 5345 | 1.02e+03 | 0.612 | 0.804 | 0.957 | 0.999 |
| B2p | D1 | 5.05 | 0.803 | 90.9 | 216 | 5383 | 1.03e+03 | 0.507 | 0.803 | 0.973 | 1 |
| B2p | D2 | 78.6 | 0.801 | 105 | 276 | 5383 | 1.03e+03 | 0.608 | 0.801 | 0.957 | 0.999 |
| B2p | D4 | 79.8 | 0.804 | 102 | 276 | 5345 | 1.02e+03 | 0.613 | 0.804 | 0.956 | 0.999 |

### Other paired comparisons

| comparison | target_recall | fa_a | fa_b | estimate | ci_low | ci_high | n_blocks | n_failed | n_series |
|---|---|---|---|---|---|---|---|---|---|
| FA(B1) − FA(B2), D2 (descriptive) | 0.8 | 103 | 112 | -9.06 | -14.8 | -2.22 | 28 | 0 | 5383 |
| FA(D2) − FA(D4), B1 (descriptive; D2 thresholds grid) | 0.8 | 103 | 97 | 5.69 | -7.35 | 15.9 | 28 | 0 | 5345 |

## north_malmbanan

- Corridor points in region: 148,754; presumed stable: 32,697; qualifying segment-tracks: 2,610.

### Operating points (recall 0.8 at Δv = 10 mm/yr)

| baseline | detector | h | recall | fa_100km_yr | median_delay_days | n_series | km_yr | recall_dv5 | recall_dv10 | recall_dv20 | recall_dv40 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B1 | D1 | 6.85 | 0.8 | 14.9 | 324 | 2610 | 476 | 0.352 | 0.8 | 0.995 | 1 |
| B1 | D2 | 122 | 0.802 | 10.5 | 378 | 2610 | 476 | 0.354 | 0.802 | 0.997 | 1 |
| B1 | D4 | 119 | 0.804 | 13.9 | 372 | 2530 | 462 | 0.361 | 0.804 | 0.997 | 1 |
| B2 | D1 | 6.75 | 0.803 | 13.6 | 324 | 2610 | 476 | 0.356 | 0.803 | 0.995 | 1 |
| B2 | D2 | 119 | 0.805 | 10.9 | 378 | 2610 | 476 | 0.354 | 0.805 | 0.995 | 1 |
| B2 | D4 | 120 | 0.801 | 11.9 | 378 | 2530 | 462 | 0.356 | 0.801 | 0.994 | 1 |
| B2p | D1 | 7 | 0.801 | 15.5 | 318 | 2610 | 476 | 0.353 | 0.801 | 0.996 | 1 |
| B2p | D2 | 122 | 0.808 | 11.5 | 378 | 2610 | 476 | 0.361 | 0.808 | 0.996 | 1 |
| B2p | D4 | 122 | 0.802 | 11.9 | 378 | 2530 | 462 | 0.358 | 0.802 | 0.996 | 1 |

### Other paired comparisons

| comparison | target_recall | fa_a | fa_b | estimate | ci_low | ci_high | n_blocks | n_failed | n_series |
|---|---|---|---|---|---|---|---|---|---|
| FA(B1) − FA(B2), D2 (descriptive) | 0.8 | 10.5 | 10.9 | -0.42 | -6.11 | 3.16 | 23 | 0 | 2610 |
| FA(D2) − FA(D4), B1 (descriptive; D2 thresholds grid) | 0.8 | 10.6 | 13.9 | -3.25 | -6.68 | 0.4 | 22 | 0 | 2530 |

## Stated limitations

*Added 2026-12-18 without re-running: the numbers above are unchanged. The generator now writes this section too.*

- **Look-ahead in the stable-point filter.** "Presumed stable" (A4) uses EGMS
  `mean_velocity` and `acceleration`. EGMS computes both over the whole release
  (2021-2025), including the 2024-25 monitoring window that is scored here. Segments that
  drift during monitoring are therefore more likely to be dropped, so these false-alarm
  rates are probably a lower bound for the real network. The filter was pre-registered and
  is not changed here; amendment A6 adds a sensitivity check that selects stable points
  from pre-2024 data only.
- **"False" alarms are not all false.** A ±2 mm/yr filter cannot exclude real slow motion,
  so some alarms on clean series may be real ground motion. Cross-track agreement (H3′, A6)
  tests this.
- **Synthetic changes only.** Recall and delay come from injected linear velocity changes
  on one track; real precursors may have other shapes.
