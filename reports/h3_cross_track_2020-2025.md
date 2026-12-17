# H3′: cross-track agreement — EGMS L2B 2020-2025

Generated 2026-12-18 03:28. Design fixed in PREREGISTRATION.md amendment A6 (committed before this analysis was run).

**Primary verdict (D2 alarms, same direction, shuffle within track × kind, one-sided p < 0.05 in each region): not supported in either region.**

![H3′](figures/h3_cross_track_2020-2025.png)

## west_sweden

- Qualifying presumed-stable segment-tracks: 5,383. A4 operating threshold for B1/D2: h = 76.2 (recall 0.802, 103 alarms per 100 track-km-yr).
- Alerted (any clean-series alarm in monitoring): 905 of 5,383 segment-tracks.

### H3′ tests

| alerts | test | agreement | null_mean | null_p95 | ratio | p | n_rows | n_alerts | n_pairs |
|---|---|---|---|---|---|---|---|---|---|
| D2 alarms (clean series) | same direction; shuffle within track × kind | 0.178 | 0.178 | 0.204 | 1 | 0.503 | 4708 | 792 | 5896 |
| D2 alarms (clean series) | same direction; shuffle within track × kind × 5 km block | 0.178 | 0.18 | 0.205 | 0.992 | 0.518 | 4708 | 792 | 5896 |
| D2 alarms (clean series) | opposite direction, no sign (context) | 0.201 | 0.18 | 0.2 | 1.11 | 0.0509 | 4814 | 798 | 9552 |
| S_v top 5%, same sign | same direction; shuffle within track × kind | 0.651 | 0.064 | 0.0885 | 10.2 | 0.000999 | 7192 | 364 | 9574 |
| S_v top 5%, same sign | same direction; shuffle within track × kind × 5 km block | 0.651 | 0.151 | 0.184 | 4.32 | 0.000999 | 7192 | 364 | 9574 |
| S_v top 5%, same sign | opposite direction, no sign (context) | 0.616 | 0.0634 | 0.0818 | 9.72 | 0.000999 | 7289 | 375 | 15778 |

- `agreement`: share of alerted segment-tracks whose partner track is also alerted (over ordered pairs). `ratio`: agreement ÷ mean under the shuffle.
- Rank correlation (Spearman) of S_v between same-direction tracks on the same segment: **0.59** over 4,787 pairs (descriptive).

### Confirmation rule as an alarm filter (descriptive)

Units: segments seen by ≥ 2 qualifying tracks of one orbit direction (2,156). Every member track gets the same change from a common date. Rates are per 100 km of corridor per year (not track-km). Timing between tracks is ignored.

| rule | h | recall | fa_100km_yr | median_delay_days | n_series | km_yr | recall_dv5 | recall_dv10 | recall_dv20 | recall_dv40 |
|---|---|---|---|---|---|---|---|---|---|---|
| any track (1 of n) | 132 | 0.801 | 54.7 | 313 | 2156 | 411 | 0.59 | 0.801 | 0.955 | 1 |
| 2 of n tracks | 67.5 | 0.801 | 30.4 | 289 | 2156 | 411 | 0.562 | 0.801 | 0.964 | 1 |

FA(any) − FA(2 of n) = 24.3 per 100 km-yr, 95% CI [16.7, 33.8] (28 blocks).

## north_malmbanan

- Qualifying presumed-stable segment-tracks: 2,610. A4 operating threshold for B1/D2: h = 122 (recall 0.802, 10.5 alarms per 100 track-km-yr).
- Alerted (any clean-series alarm in monitoring): 50 of 2,610 segment-tracks.

### H3′ tests

| alerts | test | agreement | null_mean | null_p95 | ratio | p | n_rows | n_alerts | n_pairs |
|---|---|---|---|---|---|---|---|---|---|
| D2 alarms (clean series) | same direction; shuffle within track × kind | 0 | 0.0149 | 0.0533 | 0 | 1 | 2252 | 43 | 3902 |
| D2 alarms (clean series) | same direction; shuffle within track × kind × 5 km block | 0 | 0.0133 | 0.0513 | 0 | 1 | 2252 | 43 | 3902 |
| D2 alarms (clean series) | opposite direction, no sign (context) | 0.0684 | 0.019 | 0.0541 | 3.6 | 0.02 | 2361 | 45 | 5826 |
| S_v top 5%, same sign | same direction; shuffle within track × kind | 0.181 | 0.0293 | 0.0481 | 6.17 | 0.000999 | 4924 | 226 | 9232 |
| S_v top 5%, same sign | same direction; shuffle within track × kind × 5 km block | 0.181 | 0.0626 | 0.0898 | 2.89 | 0.000999 | 4924 | 226 | 9232 |
| S_v top 5%, same sign | opposite direction, no sign (context) | 0.143 | 0.051 | 0.0722 | 2.81 | 0.000999 | 4925 | 226 | 13696 |

- `agreement`: share of alerted segment-tracks whose partner track is also alerted (over ordered pairs). `ratio`: agreement ÷ mean under the shuffle.
- Rank correlation (Spearman) of S_v between same-direction tracks on the same segment: **0.23** over 4,616 pairs (descriptive).

### Confirmation rule as an alarm filter (descriptive)

Units: segments seen by ≥ 2 qualifying tracks of one orbit direction (851). Every member track gets the same change from a common date. Rates are per 100 km of corridor per year (not track-km). Timing between tracks is ignored.

| rule | h | recall | fa_100km_yr | median_delay_days | n_series | km_yr | recall_dv5 | recall_dv10 | recall_dv20 | recall_dv40 |
|---|---|---|---|---|---|---|---|---|---|---|
| any track (1 of n) | 173 | 0.813 | 3.22 | 388 | 851 | 155 | 0.336 | 0.813 | 0.998 | 1 |
| 2 of n tracks | 115 | 0.806 | 1.93 | 382 | 851 | 155 | 0.333 | 0.806 | 0.998 | 1 |

FA(any) − FA(2 of n) = 1.29 per 100 km-yr, 95% CI [-1.14, 8.57] (20 blocks).

## How to read this

- Agreement above chance means some alarms are spatially coherent signal seen by two independent acquisition geometries: real ground motion on ground the A4 filter called stable, or an artefact shared by both tracks' processing. Agreement at chance means the alarms are specific to one track, so a confirmation rule removes them cheaply.
- Same-direction tracks differ in incidence angle (by up to about 20% in LOS sensitivity), which the injections in the confirmation rule ignore.
