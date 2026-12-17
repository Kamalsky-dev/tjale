# Look-ahead check for the H1 benchmark — EGMS L2B 2020-2025

Generated 2026-12-18 03:26. Pre-registered as a descriptive check in PREREGISTRATION.md amendment A6.

The A4 filter selects presumed-stable points from EGMS `mean_velocity` and `acceleration`, which EGMS estimates over the whole release, including the 2024-25 monitoring period. `pre2024` applies the same thresholds to a B1 velocity and a quadratic acceleration fitted to acquisitions before 2024 only. Coherence (≥ 0.7) is still EGMS's whole-release value in both.

Baseline B1; operating point recall 0.8 at Δv = 10 mm/yr; false alarms per 100 track-km-yr (A4 count); 95% CI from 2,000 resamples of 5 km blocks with the threshold recalibrated in each. The two filters select different series, so the rows are not paired.

| region | stable filter | detector | stable points | segment-tracks | fa_100km_yr | fa_ci_low | fa_ci_high | h | recall_dv5 | median_delay_days |
|---|---|---|---|---|---|---|---|---|---|---|
| west_sweden | egms | D1 | 59119 | 5383 | 81.7 | 54.6 | 120 | 5 | 0.496 | 216 |
| west_sweden | egms | D2 | 59119 | 5383 | 103 | 82.3 | 124 | 76.2 | 0.608 | 276 |
| west_sweden | pre2024 | D1 | 35097 | 4249 | 142 | 105 | 196 | 5.15 | 0.502 | 216 |
| west_sweden | pre2024 | D2 | 35097 | 4249 | 104 | 85.3 | 127 | 79.8 | 0.604 | 282 |
| north_malmbanan | egms | D1 | 32697 | 2610 | 14.9 | 8.26 | 25.4 | 6.85 | 0.352 | 324 |
| north_malmbanan | egms | D2 | 32697 | 2610 | 10.5 | 7.33 | 15.6 | 122 | 0.354 | 378 |
| north_malmbanan | pre2024 | D1 | 13463 | 1462 | 26.6 | 12.1 | 48.9 | 7.5 | 0.354 | 324 |
| north_malmbanan | pre2024 | D2 | 13463 | 1462 | 13.5 | 6.86 | 21.5 | 136 | 0.347 | 378 |
