# S1: held-out 2025 fit of seasonal baselines — north_malmbanan, EGMS L2B 2020-2025

Generated 2026-12-15 18:58. Pre-registered in PREREGISTRATION.md (S1, amendments A1–A3); hashes in reports/prereg_hash.txt. B2p = B2′ (sinusoid + weather anomalies, A2); B1 − B2p is the confirmatory S1′ test here.

- Train: acquisitions before 2025-01-01; test: 2025. Months with acquisitions: 6, 7, 8, 9, 10.
- Population: points within 50 m of the corridor network, temporal coherence ≥ 0.6: **122,468** points (6 products).
- Difference = MAE(first) − MAE(second); positive means the second model is better.
- 95% CI: 2,000 bootstrap resamples of spatial blocks; differences under 0.1 mm are called negligible.

## Results

| comparison | subset | estimate | ci_low | ci_high | n_blocks | n_points | verdict |
|---|---|---|---|---|---|---|---|
| B1 − B2p | primary (S1′) | -0.183 | -0.19 | -0.177 | 24 | 122468 | first model better |
| B1 − B2p | S1′ without 3 km around Kirunavaara mine (A3) | -0.183 | -0.189 | -0.177 | 24 | 98680 | descriptive: first model better |
| B1 − B2 | primary | -0.016 | -0.022 | -0.01 | 24 | 122468 | negligible |
| B0 − B1 | primary | -0.059 | -0.067 | -0.051 | 24 | 122468 | negligible |
| B1 − B2 | coherence ≥ 0.5 | -0.015 | -0.021 | -0.009 | 24 | 145525 | negligible |
| B1 − B2 | coherence ≥ 0.7 | -0.016 | -0.029 | -0.002 | 24 | 57254 | negligible |
| B1 − B2 | blocks 2.5 km | -0.018 | -0.023 | -0.013 | 48 | 122468 | negligible |
| B1 − B2 | blocks 10 km | -0.016 | -0.022 | -0.01 | 12 | 122468 | negligible |
| B1 − B2 | road only | -0.022 | -0.031 | -0.012 | 15 | 22092 | negligible |
| B1 − B2 | rail only | -0.016 | -0.022 | -0.009 | 19 | 100376 | negligible |
| B1 − B2 | ascending only | -0.022 | -0.028 | -0.015 | 24 | 60620 | negligible |
| B1 − B2 | descending only | -0.007 | -0.018 | 0.009 | 24 | 61848 | negligible |

## Medians (primary population)

| median MAE B0 (mm) | median MAE B1 (mm) | median MAE B2 (mm) | median MAE B2p (mm) | median train RMSE B0 (mm) | median train RMSE B1 (mm) | median train RMSE B2 (mm) | median train RMSE B2p (mm) | share B2 beats B1 | share B2p beats B1 |
|---|---|---|---|---|---|---|---|---|---|
| 3.7 | 3.76 | 3.77 | 3.95 | 4.05 | 3.89 | 3.84 | 3.74 | 0.49 | 0.336 |

Median EGMS `rmse_ts` 3.70 mm; median EGMS seasonal amplitude 2.30 mm.

## Exploratory (not pre-registered)

Splits by EGMS's own seasonal-amplitude attribute were chosen after seeing the result above. No verdicts: this generates hypotheses, it does not test them.

| comparison | subset | estimate | ci_low | ci_high | n_blocks | n_points |
|---|---|---|---|---|---|---|
| B0 − B1 | seasonality < p90 | -0.077 | -0.087 | -0.068 | 24 | 109593 |
| B1 − B2 | seasonality < p90 | -0.013 | -0.019 | -0.007 | 24 | 109593 |
| B1 − B2p | seasonality < p90 | -0.185 | -0.193 | -0.178 | 24 | 109593 |
| B0 − B1 | seasonality ≥ p90 (4.8 mm) | 0.055 | 0.041 | 0.07 | 24 | 12875 |
| B1 − B2 | seasonality ≥ p90 (4.8 mm) | -0.04 | -0.052 | -0.026 | 24 | 12875 |
| B1 − B2p | seasonality ≥ p90 (4.8 mm) | -0.177 | -0.196 | -0.151 | 24 | 12875 |
| B0 − B1 | seasonality ≥ p99 (7.7 mm) | 0.2 | 0.147 | 0.254 | 23 | 1234 |
| B1 − B2 | seasonality ≥ p99 (7.7 mm) | -0.071 | -0.108 | -0.035 | 23 | 1234 |
| B1 − B2p | seasonality ≥ p99 (7.7 mm) | -0.168 | -0.202 | -0.132 | 23 | 1234 |
