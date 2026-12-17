# Data audit: west_sweden, EGMS L2B 2020-2025

Generated 2026-12-15 18:10.

- Points in region: **165,083** across **6** products
- Observations: **25,435,527**

![timeline](figures/audit_west_sweden_2020-2025_L2B_timeline.png)

![revisit](figures/audit_west_sweden_2020-2025_L2B_revisit.png)

## Gaps per product

Gaps longer than 30 days: **24**, of which **24** are mostly in Dec–Mar.

| product_id | last_before | first_after | days | winter_fraction |
|---|---|---|---|---|
| explorer_A24-044-L2B-2025-release_west_sweden | 2021-11-30 | 2022-03-12 | 102 | 1.0 |
| explorer_A24-044-L2B-2025-release_west_sweden | 2022-11-19 | 2023-03-07 | 108 | 0.897 |
| explorer_A24-044-L2B-2025-release_west_sweden | 2023-11-26 | 2024-03-01 | 96 | 0.958 |
| explorer_A24-044-L2B-2025-release_west_sweden | 2024-11-20 | 2025-03-08 | 108 | 0.907 |
| explorer_A25-146-L2B-2025-release_west_sweden | 2021-11-25 | 2022-03-07 | 102 | 0.95 |
| explorer_A25-146-L2B-2025-release_west_sweden | 2022-11-26 | 2023-03-02 | 96 | 0.958 |
| explorer_A25-146-L2B-2025-release_west_sweden | 2023-11-21 | 2024-03-08 | 108 | 0.916 |
| explorer_A25-146-L2B-2025-release_west_sweden | 2024-11-27 | 2025-03-03 | 96 | 0.968 |
| explorer_A26-073-L2B-2025-release_west_sweden | 2021-11-26 | 2022-03-02 | 96 | 0.958 |
| explorer_A26-073-L2B-2025-release_west_sweden | 2022-11-21 | 2023-03-09 | 108 | 0.916 |
| explorer_A26-073-L2B-2025-release_west_sweden | 2023-11-28 | 2024-03-03 | 96 | 0.979 |
| explorer_A26-073-L2B-2025-release_west_sweden | 2024-11-22 | 2025-03-10 | 108 | 0.925 |
| explorer_D20-139-L2B-2025-release_west_sweden | 2021-11-25 | 2022-03-07 | 102 | 0.95 |
| explorer_D20-139-L2B-2025-release_west_sweden | 2022-11-26 | 2023-03-02 | 96 | 0.958 |
| explorer_D20-139-L2B-2025-release_west_sweden | 2023-11-21 | 2024-03-08 | 108 | 0.916 |
| explorer_D20-139-L2B-2025-release_west_sweden | 2024-11-27 | 2025-03-03 | 96 | 0.968 |
| explorer_D21-066-L2B-2025-release_west_sweden | 2021-11-26 | 2022-03-14 | 108 | 0.963 |
| explorer_D21-066-L2B-2025-release_west_sweden | 2022-11-21 | 2023-03-09 | 108 | 0.916 |
| explorer_D21-066-L2B-2025-release_west_sweden | 2023-11-28 | 2024-03-03 | 96 | 0.979 |
| explorer_D21-066-L2B-2025-release_west_sweden | 2024-11-22 | 2025-03-10 | 108 | 0.925 |
| explorer_D22-168-L2B-2025-release_west_sweden | 2021-11-21 | 2022-03-09 | 108 | 0.916 |
| explorer_D22-168-L2B-2025-release_west_sweden | 2022-11-28 | 2023-03-04 | 96 | 0.979 |
| explorer_D22-168-L2B-2025-release_west_sweden | 2023-11-23 | 2024-03-10 | 108 | 0.935 |
| explorer_D22-168-L2B-2025-release_west_sweden | 2024-11-29 | 2025-03-05 | 96 | 0.989 |

## Revisit per year (first product shown; see figure for all)

| year | n_acq | median_days | max_days |
|---|---|---|---|
| 2021 | 46 | 6.0 | 6 |
| 2022 | 21 | 12.0 | 102 |
| 2023 | 23 | 12.0 | 108 |
| 2024 | 23 | 12.0 | 96 |
| 2025 | 42 | 6.0 | 108 |

![map](figures/audit_west_sweden_2020-2025_L2B_map.png)

## Points along corridors

| kind | buffer_m | way_km | n_points | points_per_km |
|---|---|---|---|---|
| rail | 20 | 165.2 | 68597 | 415.3 |
| road | 20 | 184.6 | 57661 | 312.3 |
| rail | 50 | 165.2 | 91883 | 556.2 |
| road | 50 | 184.6 | 74552 | 403.8 |

Way length sums OSM ways, so dual carriageways count twice.

## Around the Stenungsund E6 landslide (23 Sep 2023)

| radius_m | n_points | by_direction |
|---|---|---|
| 250 | 326 | {'ascending': 137, 'descending': 189} |
| 500 | 2661 | {'ascending': 1342, 'descending': 1319} |
| 1000 | 12197 | {'ascending': 5676, 'descending': 6521} |
| 3000 | 14555 | {'ascending': 6702, 'descending': 7853} |

Releases public before the landslide: 2015-2020 (date approx.), 2015-2021 (date approx.). A vintage-honest lead-time test needs one of these (archived; on request).
