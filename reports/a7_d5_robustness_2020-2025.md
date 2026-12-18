# A7: is D5's advantage robust? — EGMS L2B 2020-2025

Generated 2026-12-18 23:16. Design fixed in PREREGISTRATION.md amendment A7, committed after the A6 results and before any A7 model was trained or any new change shape injected. Code: `src/tjale/dl/a7.py`. Hardware: NVIDIA GeForce RTX 4060 Laptop GPU; PyTorch 2.11.0+cu128.

## Part 1 (primary): time-forward holdout

D5-TF never saw an acquisition from 2024 or later in training; it scores the unchanged A4 benchmark out-of-fold. False-alarmed segment-tracks per 100 track-km-yr at recall 0.8 (Δv = 10 mm/yr); the CI is for FA(D2) − FA(D5-TF).

**Verdict (A7 rule): does not survive in both regions.**

| region | target_recall | fa1_D2 | fa1_D5 | fa1_D5TF | estimate | ci_low | ci_high | n_blocks | n_failed |
|---|---|---|---|---|---|---|---|---|---|
| west_sweden | 0.8 | 88.2 | 4.29 | 114 | -25.3 | -50.2 | 3.37 | 28 | 0 |
| north_malmbanan | 0.8 | 10.5 | 1.05 | 49.1 | -38.6 | -90.5 | -9.64 | 23 | 0 |

## Part 2 (primary): change shapes D5 was not trained on

Recall at a matched budget of 10 false-alarmed segment-tracks per 100 track-km-yr; the CI is for recall(D5) − recall(D2).

- **step: mixed / no difference.**
- **settlement: D5 better.**
- **seasonal: D5 better.**

| region | shape | recall_D2 | recall_D5 | estimate | ci_low | ci_high | n_failed |
|---|---|---|---|---|---|---|---|
| west_sweden | step_10 | 0.948 | 0.935 | -0.013 | -0.0276 | 0.00278 | 0 |
| north_malmbanan | step_10 | 0.874 | 0.817 | -0.0563 | -0.138 | -0.00732 | 0 |
| west_sweden | settlement_10 | 0.803 | 0.944 | 0.141 | 0.117 | 0.173 | 0 |
| north_malmbanan | settlement_10 | 0.787 | 0.885 | 0.0973 | 0.0171 | 0.165 | 0 |
| west_sweden | seasonal_5 | 0.0548 | 0.347 | 0.292 | 0.258 | 0.323 | 0 |
| north_malmbanan | seasonal_5 | 0.133 | 0.397 | 0.264 | 0.152 | 0.328 | 0 |

![A7](figures/a7_d5_robustness_2020-2025.png)

Shapes: step = −S from t0; settlement = −S·(1 − exp(−τ/0.25 yr)); seasonal = +A·min(τ, 1 yr)·cos(2π(t − mid-February)).

## west_sweden

- A4 series: 5,383 segment-tracks (59,119 presumed-stable points). D5-TF training series: 5,383 (baseline before 2023-01-01, monitoring 2023).
- Check: D2 scored by the A7 code gives 88.2 false-alarmed segment-tracks per 100 track-km-yr at recall 0.802 (A6 report: same series, same t0).

### Recall at the matched budget (10 per 100 track-km-yr)

| shape | D1 | D2 | D5 | D5-TF |
|---|---|---|---|---|
| ramp_10 | 0.701 | 0.607 | 0.85 | 0.379 |
| step_10 | 0.921 | 0.948 | 0.935 | 0.84 |
| settlement_10 | 0.852 | 0.803 | 0.944 | 0.648 |
| seasonal_5 | 0.18 | 0.0548 | 0.347 | 0.241 |

### Recall at each detector's A4 operating point (recall 0.8 on the ramp)

Sizes: ramp Δv in mm/yr; step and settlement in mm; seasonal amplitude in mm.

| injection | D1 | D2 | D5 | D5-TF |
|---|---|---|---|---|
| false alarms (per 100 track-km-yr) | 34.8 | 88.2 | 4.29 | 114 |
| ramp_5 | 0.496 | 0.608 | 0.392 | 0.509 |
| ramp_10 | 0.801 | 0.802 | 0.801 | 0.806 |
| ramp_20 | 0.97 | 0.957 | 0.983 | 0.98 |
| ramp_40 | 1 | 0.999 | 1 | 0.999 |
| step_5 | 0.685 | 0.879 | 0.404 | 0.772 |
| step_10 | 0.976 | 0.997 | 0.89 | 0.976 |
| step_20 | 1 | 1 | 0.999 | 1 |
| settlement_5 | 0.58 | 0.763 | 0.414 | 0.668 |
| settlement_10 | 0.936 | 0.969 | 0.904 | 0.945 |
| settlement_20 | 1 | 1 | 1 | 0.999 |
| seasonal_2.5 | 0.127 | 0.214 | 0.0509 | 0.359 |
| seasonal_5 | 0.347 | 0.365 | 0.249 | 0.629 |
| seasonal_10 | 0.673 | 0.657 | 0.631 | 0.844 |
| median delay, days (ramp 10) | 216 | 276 | 234 | 150 |
| median delay, days (step 10) | 12 | 96 | 24 | 12 |
| median delay, days (settlement 10) | 108 | 186 | 120 | 72 |
| median delay, days (seasonal 5) | 342 | 378 | 366 | 318 |

### 2-of-n confirmation (2,156 units; false-alarmed units per 100 km of corridor per year at recall 0.8)

| detector | rule | recall | fa_100km_yr |
|---|---|---|---|
| D2 | any track (1 of n) | 0.805 | 59.8 |
| D2 | 2 of n tracks | 0.804 | 33.8 |
| D5 | any track (1 of n) | 0.801 | 2.43 |
| D5 | 2 of n tracks | 0.801 | 0.243 |

### Training seeds (A6 recipe; seed round 0 reproduces A6)

| seed round | fa1_100km_yr | fa_ci_low | fa_ci_high | recall_dv5 |
|---|---|---|---|---|
| 0 | 4.29 | 2.72 | 6.51 | 0.392 |
| 1 | 4.87 | 3.38 | 6.52 | 0.394 |
| 2 | 5.26 | 3.24 | 7.31 | 0.396 |

### D5-TF training (out-of-fold)

| fold | train_series | test_series | last_epoch_loss | seconds |
|---|---|---|---|---|
| 0 | 4233 | 1150 | 0.496 | 26.2 |
| 1 | 4022 | 1361 | 0.5 | 23.2 |
| 2 | 4113 | 1270 | 0.5 | 24.4 |
| 3 | 4515 | 868 | 0.498 | 25.9 |
| 4 | 4649 | 734 | 0.492 | 25.8 |

## north_malmbanan

- A4 series: 2,610 segment-tracks (32,697 presumed-stable points). D5-TF training series: 2,610 (baseline before 2023-01-01, monitoring 2023).
- Check: D2 scored by the A7 code gives 10.5 false-alarmed segment-tracks per 100 track-km-yr at recall 0.802 (A6 report: same series, same t0).

### Recall at the matched budget (10 per 100 track-km-yr)

| shape | D1 | D2 | D5 | D5-TF |
|---|---|---|---|---|
| ramp_10 | 0.8 | 0.784 | 0.952 | 0.587 |
| step_10 | 0.789 | 0.874 | 0.817 | 0.741 |
| settlement_10 | 0.748 | 0.787 | 0.885 | 0.593 |
| seasonal_5 | 0.177 | 0.133 | 0.397 | 0.101 |

### Recall at each detector's A4 operating point (recall 0.8 on the ramp)

Sizes: ramp Δv in mm/yr; step and settlement in mm; seasonal amplitude in mm.

| injection | D1 | D2 | D5 | D5-TF |
|---|---|---|---|---|
| false alarms (per 100 track-km-yr) | 9.87 | 10.5 | 1.05 | 49.1 |
| ramp_5 | 0.352 | 0.354 | 0.298 | 0.475 |
| ramp_10 | 0.8 | 0.802 | 0.8 | 0.802 |
| ramp_20 | 0.995 | 0.997 | 0.997 | 0.963 |
| ramp_40 | 1 | 1 | 1 | 1 |
| step_5 | 0.33 | 0.425 | 0.155 | 0.504 |
| step_10 | 0.789 | 0.885 | 0.597 | 0.871 |
| step_20 | 0.996 | 1 | 0.973 | 0.997 |
| settlement_5 | 0.302 | 0.333 | 0.195 | 0.399 |
| settlement_10 | 0.748 | 0.803 | 0.655 | 0.764 |
| settlement_20 | 0.994 | 0.999 | 0.982 | 0.979 |
| seasonal_2.5 | 0.0414 | 0.0433 | 0.0207 | 0.119 |
| seasonal_5 | 0.177 | 0.146 | 0.166 | 0.251 |
| seasonal_10 | 0.625 | 0.531 | 0.623 | 0.626 |
| median delay, days (ramp 10) | 324 | 378 | 330 | 336 |
| median delay, days (step 10) | 12 | 339 | 72 | 24 |
| median delay, days (settlement 10) | 276 | 366 | 282 | 258 |
| median delay, days (seasonal 5) | 354 | 402 | 354 | 366 |

### 2-of-n confirmation (851 units; false-alarmed units per 100 km of corridor per year at recall 0.8)

| detector | rule | recall | fa_100km_yr |
|---|---|---|---|
| D2 | any track (1 of n) | 0.807 | 3.22 |
| D2 | 2 of n tracks | 0.805 | 1.93 |
| D5 | any track (1 of n) | 0.8 | 0 |
| D5 | 2 of n tracks | 0.8 | 0 |

### Training seeds (A6 recipe; seed round 0 reproduces A6)

| seed round | fa1_100km_yr | fa_ci_low | fa_ci_high | recall_dv5 |
|---|---|---|---|---|
| 0 | 1.05 | 0.189 | 1.86 | 0.298 |
| 1 | 0.42 | 0 | 1.23 | 0.261 |
| 2 | 0.63 | 0 | 1.46 | 0.251 |

### D5-TF training (out-of-fold)

| fold | train_series | test_series | last_epoch_loss | seconds |
|---|---|---|---|---|
| 0 | 1571 | 1039 | 0.557 | 9.86 |
| 1 | 2082 | 528 | 0.552 | 12.4 |
| 2 | 2302 | 308 | 0.559 | 12.9 |
| 3 | 2313 | 297 | 0.55 | 13.3 |
| 4 | 2172 | 438 | 0.561 | 12.2 |

## Stated limitations

- All shapes are synthetic and added to presumed-stable series; real precursors may look like none of them.
- Train and test use the same presumed-stable points, chosen with EGMS whole-release attributes (look-ahead stated in the H1 report).
- D5-TF sees one monitoring year (2023) in training and two (2024-25) in test, and no Sentinel-1C acquisitions (2025); both are part of what is tested.

## Post-hoc diagnostic (not pre-registered): when do first false alarms fall?

*Added 2026-12-18 after the results above; the pre-registered numbers and verdicts are
unchanged.* Question: does D5-TF fail because it extrapolates beyond its single training
year (its alarms would then bunch in 2025), or because it scores stable series high
throughout? Each detector is at its A4 operating threshold (recall 0.8 on the ramp).
Script: `scripts/a7_posthoc_timing.py`; numbers: `a7_posthoc_timing_2020-2025.json`.

| region | detector | first false alarms | share in 2025 | median clean probability 2024H1 / 2024H2 / 2025H1 / 2025H2 |
|---|---|---|---|---|
| west_sweden | D2 | 905 | 0.99 | – |
| west_sweden | D5 | 44 | 0.93 | 0.04 / 0.10 / 0.13 / 0.26 |
| west_sweden | D5-TF | 1,165 | 0.81 | 0.18 / 0.30 / 0.22 / 0.36 |
| north_malmbanan | D2 | 50 | 1.00 | – |
| north_malmbanan | D5 | 5 | 0.80 | 0.03 / 0.11 / 0.12 / 0.29 |
| north_malmbanan | D5-TF | 234 | 0.72 | 0.12 / 0.39 / 0.20 / 0.40 |

About two thirds of monitoring acquisitions fall in 2025 in both regions.

## How to read this

- D5-TF's first false alarms are *less* concentrated in 2025 than D2's. Its scores on
  stable series are already high in the second half of 2024, within one year of its
  baseline split, which is the horizon it was trained on. Extrapolating "years since
  split" past one year is therefore not the main reason it fails.
- The A6 model's advantage came from training on other places in the test period: it
  learned what normal 2024-25 residuals look like across the region (residual drift
  growing with time since the baseline, the 2025 Sentinel-1C calendar, regional
  common-mode signal). A monitoring system does not have that before the period happens.
- The held-out-shape results (part 2) favour the A6 model on settlement and seasonal
  heave. That model shares the test period, so part 2 does not rescue D5. D5-TF is
  behind D2 on every shape in Kiruna and on all but seasonal heave in West Sweden.
- Spatial block cross-validation alone is not a sufficient test for learned InSAR
  detectors. The test period must also follow the training period. A rolling-origin
  design (retrain each quarter on all data up to its start, score the next quarter) would
  measure what a deployed, regularly retrained D5 can do. It is not run here.
