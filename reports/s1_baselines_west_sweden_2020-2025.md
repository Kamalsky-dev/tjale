# S1: held-out 2025 fit of seasonal baselines — west_sweden, EGMS L2B 2020-2025

Generated 2026-12-15 18:58. Pre-registered in PREREGISTRATION.md (S1, amendments A1–A3); hashes in reports/prereg_hash.txt. B2p = B2′ (sinusoid + weather anomalies, A2).

- Train: acquisitions before 2025-01-01; test: 2025. Months with acquisitions: 3, 4, 5, 6, 7, 8, 9, 10, 11.
- Population: points within 50 m of the corridor network, temporal coherence ≥ 0.6: **140,103** points (6 products).
- Difference = MAE(first) − MAE(second); positive means the second model is better.
- 95% CI: 2,000 bootstrap resamples of spatial blocks; differences under 0.1 mm are called negligible.

## Results

| comparison | subset | estimate | ci_low | ci_high | n_blocks | n_points | verdict |
|---|---|---|---|---|---|---|---|
| B1 − B2 | primary | 0.015 | 0.009 | 0.021 | 28 | 140103 | negligible |
| B0 − B1 | primary | -0.022 | -0.028 | -0.015 | 28 | 140103 | negligible |
| B1 − B2 | coherence ≥ 0.5 | 0.013 | 0.007 | 0.019 | 28 | 152163 | negligible |
| B1 − B2 | coherence ≥ 0.7 | 0.012 | 0.006 | 0.018 | 28 | 78218 | negligible |
| B1 − B2 | blocks 2.5 km | 0.013 | 0.008 | 0.019 | 70 | 140103 | negligible |
| B1 − B2 | blocks 10 km | 0.017 | 0.009 | 0.024 | 13 | 140103 | negligible |
| B1 − B2 | road only | 0.008 | 0.003 | 0.013 | 22 | 64509 | negligible |
| B1 − B2 | rail only | 0.017 | 0.009 | 0.025 | 24 | 75594 | negligible |
| B1 − B2 | ascending only | 0.012 | 0.006 | 0.018 | 28 | 68646 | negligible |
| B1 − B2 | descending only | 0.018 | 0.012 | 0.025 | 28 | 71457 | negligible |

## Medians (primary population)

| median MAE B0 (mm) | median MAE B1 (mm) | median MAE B2 (mm) | median MAE B2p (mm) | median train RMSE B0 (mm) | median train RMSE B1 (mm) | median train RMSE B2 (mm) | median train RMSE B2p (mm) | share B2 beats B1 | share B2p beats B1 |
|---|---|---|---|---|---|---|---|---|---|
| 3.35 | 3.37 | 3.36 | 3.4 | 3.79 | 3.67 | 3.64 | 3.6 | 0.522 | 0.446 |

Median EGMS `rmse_ts` 3.60 mm; median EGMS seasonal amplitude 1.20 mm.

## Exploratory (not pre-registered)

Splits by EGMS's own seasonal-amplitude attribute were chosen after seeing the result above, and B2′ was defined after seeing it (A2). No verdicts: this generates hypotheses, it does not test them.

| comparison | subset | estimate | ci_low | ci_high | n_blocks | n_points |
|---|---|---|---|---|---|---|
| B1 − B2p | all (B2′ motivated by this data) | -0.024 | -0.028 | -0.02 | 28 | 140103 |
| B0 − B1 | seasonality < p90 | -0.045 | -0.049 | -0.042 | 28 | 124095 |
| B1 − B2 | seasonality < p90 | 0.02 | 0.014 | 0.026 | 28 | 124095 |
| B1 − B2p | seasonality < p90 | -0.024 | -0.028 | -0.019 | 28 | 124095 |
| B0 − B1 | seasonality ≥ p90 (2.3 mm) | 0.149 | 0.127 | 0.173 | 28 | 16008 |
| B1 − B2 | seasonality ≥ p90 (2.3 mm) | -0.016 | -0.024 | -0.008 | 28 | 16008 |
| B1 − B2p | seasonality ≥ p90 (2.3 mm) | -0.026 | -0.033 | -0.02 | 28 | 16008 |
| B0 − B1 | seasonality ≥ p99 (3.7 mm) | 0.439 | 0.378 | 0.492 | 28 | 1447 |
| B1 − B2 | seasonality ≥ p99 (3.7 mm) | -0.04 | -0.074 | -0.003 | 28 | 1447 |
| B1 − B2p | seasonality ≥ p99 (3.7 mm) | -0.025 | -0.045 | -0.005 | 28 | 1447 |
| B1 − B2p | road only | -0.028 | -0.033 | -0.024 | 22 | 64509 |
| B1 − B2p | rail only | -0.021 | -0.027 | -0.015 | 24 | 75594 |
| B1 − B2p | ascending only | -0.021 | -0.025 | -0.017 | 28 | 68646 |
| B1 − B2p | descending only | -0.026 | -0.031 | -0.021 | 28 | 71457 |
