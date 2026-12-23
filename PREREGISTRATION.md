# Pre-registration

Written 2026-12-15, **before** any baseline, detector or evaluation result was computed on
EGMS data. Its SHA-256 is recorded in `reports/prereg_hash.txt` at the time of writing, and
the file is committed before the first result is published. Later changes go in the
amendment log at the end, with dates and reasons. Negative and null results are reported.

What had been seen before writing: the data audit only (`reports/audit_west_sweden_2020-2025_L2B.md`):
acquisition dates, gaps, revisit, point counts and the tile mean velocities on the map.
No model had been fitted.

## Data actually available

- EGMS Calibrated (L2B), **latest release only** (labelled 2020–2025; acquisitions
  2021-03 → 2025-11). Read from the EGMS Explorer's map endpoints because the archive
  download is broken (see README). 6 tracks (3 ascending, 3 descending) over West Sweden.
- Points within 50 m of the OSM road/rail network, plus within 1 km of the Stenungsund
  E6 landslide (23 Sep 2023).
- Weather: SMHI daily mean air temperature (stations 81040, 82230, 71510), daily
  precipitation (81040, 81140, 81210).

## Common definitions

- **Population P:** points within 50 m of the corridor network (the screening target),
  with `temporal_coherence ≥ 0.6`. Sensitivity: coherence ≥ 0.5 and ≥ 0.7.
- **Time:** t in years since 2021-01-01. Displacement in mm along the line of sight (LOS).
- **Covariates per acquisition date**, averaged over the available stations of each kind:
  - `T7`: mean daily air temperature over the 7 days ending on the acquisition date (°C).
  - `F`: √ADDF, accumulated freezing degree-days since 1 August (√(°C·day)).
  - `P30`: precipitation summed over the 30 days ending on the acquisition date (mm).
  Covariates are standardised with the training-period mean and standard deviation.
- **Spatial blocks:** 5 km × 5 km squares on the SWEREF99 TM grid (EPSG:3006).
  Sensitivity: 2.5 km and 10 km. Every resample keeps whole blocks, with all tracks inside.
- **Bootstrap:** 2,000 resamples of blocks with replacement. Percentile 95% CI.

## Baselines (fitted per point by ordinary least squares)

- **B0:** d = a + v·t
- **B1:** d = a + v·t + c·cos 2πt + s·sin 2πt
- **B2:** d = a + v·t + β₁·T7 + β₂·F + β₃·P30
- **B3 (gap-aware, later):** B2 + one offset per winter gap. Specified before it is fitted.

## S1 — secondary check: out-of-sample fit of the baselines

S1 answers "which baseline describes the next season better, given the weather that
happened". It does **not** replace H1, which is about false alarms.

- **Train:** acquisitions before 2025-01-01. **Test:** acquisitions in 2025.
- **Metric:** per point, the mean absolute error (MAE, mm) of the test-period prediction.
  Both the test series and the prediction are referenced to the last training acquisition
  (each point's own value there), so only the change after training is scored.
- **Statistic:** ΔMAE(B1−B2) per point, averaged within each block, then averaged over
  blocks.
- **Decision rule:**
  - B2 is better if the 95% block-bootstrap CI of the mean ΔMAE lies above 0.
  - B1 is better if the CI lies below 0.
  - Otherwise there is no detectable difference.
  - Any difference whose point estimate is smaller than **0.1 mm** is called negligible,
    whatever the CI.
- **Also reported, with the same rule, as context:** ΔMAE(B0−B1); breakdowns by kind
  (road/rail) and by orbit direction; and the sensitivity settings above. Breakdowns are
  descriptive.

## H1 — false alarms on stable points (primary, unchanged from the plan)

A seasonal baseline driven by degree-days and weather (B2) gives fewer false alarms on
stable points than a pure sinusoid (B1), at equal recall.

- **Metric:** false alarms per 100 km-yr at recall 0.8, from synthetic injections into
  presumed-stable real series. The injection design and the detector are those of the
  plan (§7.4, D2 CUSUM).
- **Rule:** paired spatial-block bootstrap. B2 wins if the 95% CI of the difference
  (B1 − B2) lies above 0.
- **Not set yet** (to be fixed in an amendment before evaluation): the exact definition of
  "presumed stable" and the injection magnitudes.

## H2 — gap-aware detection (unchanged)

Share of false alarms within ±1 acquisition of a winter-gap boundary, B3 vs B2, same test
as H1.

## H3′ — cross-track agreement (substitute for H3 while only one release is available)

Segment alerts from one track agree with alerts from another overlapping track of the same
orbit direction more often than chance.

- **Metric:** share of alerted 100 m segments that are also alerted on the other track.
- **Rule:** permutation test, shuffling alerts among segments of the same corridor kind
  (1,000 permutations). One-sided p < 0.05.
- The original H3 (persistence across releases) is deferred until two releases are
  available.

## H4′ — forecast within the release (substitute for H4)

- Train before 2025-01-01, verify on 2025. Linear + seasonal (B1, B2) vs. learned models.
- MAE and interval coverage by cluster, with a paired block bootstrap per cluster.
- This tests forecasting only, not robustness to reprocessing.

## H5 — Stenungsund (descriptive)

- Rank of the E6 failure segment among all segments over time, using data cut at
  2023-09-22.
- **Known bias, stated in every result:** the 2025 processing selected scatterers and
  references using post-slide data. Scatterers destroyed by the slide are probably missing
  (survivorship), so this is not what an analyst could have seen in 2023.
- A vintage-honest version needs the 2015–2020 or 2015–2021 release.

## Amendment log

**A1 — 2026-12-15, before any real-data fit.** S1 metric: drop the re-referencing to the
last training acquisition. Test observations are compared directly with the prediction of
the model fitted on the training period; its intercept already sets the level.
*Reason:* the unit test with synthetic series (tests/test_baselines.py) showed that a
single-acquisition reference adds that acquisition's noise to every test error. With
0.5 mm noise this reversed the ranking for 10% of points whose true answer was known.
Nothing else changes. The original text is kept above and is superseded on this point.

**A2 — 2026-12-15, after the S1 result, before B2′ was fitted to any data.** New baseline B2′.
This replaces B2 in H1's primary comparison.

*Disclosure.* Motivated by the S1 result on West Sweden:
- B2 beat B1 by only 0.015 mm, a negligible difference.
- In an exploratory split, B2 was slightly worse than B1 among the 10% most seasonal points.

B2 forces displacement to move in step with the weather. A sinusoid can absorb a phase lag, but cannot use this year's weather. B2′ keeps the sinusoid and adds year-specific weather **anomalies**.

*Definition.*

- **B2′:** d = a + v·t + c·cos 2πt + s·sin 2πt + β₁·ΔT7 + β₂·ΔT30 + β₃·ΔP30
- `T30`: mean daily air temperature over the 30 days ending on the acquisition date (at least 15 days present). `T7` and `P30` are as before.
- ΔX = X − clim_X(day of year).
  - clim_X: least-squares fit of a mean plus 3 annual harmonics to the station-averaged daily X over 2010-01-01 – 2020-12-31.
  - That period is before the EGMS data, so there is no overlap with any training or test acquisition.
- The two temperature windows (7 and 30 days) stand in for a lagged response. No lag is fitted or selected from the data.
- Anomalies are standardised with the training-period mean and standard deviation, as before.

*Use.*

- **H1:** the primary comparison is now **B1 vs B2′**, with the same metric and rule. B1 vs B2 is kept as a secondary comparison and reported.
- **S1 on West Sweden with B2′:** **exploratory only**, because the same data motivated B2′.
- **S1′ (confirmatory):** the S1 procedure and decision rule unchanged, comparing B1 vs B2′, on region `north_malmbanan`.
  - Its EGMS data had not been fetched or seen when this amendment was written.
  - Weather: the nearest SMHI stations by the same rule as for West Sweden.
  - Corridor network: OSM, same classes.

**A3 — 2026-12-15, while the north_malmbanan series were downloading, before any were read.**
Sensitivity check for S1′ only; the primary S1′ test and its decision rule are unchanged.

- **What:** repeat S1′ excluding points within 3 km of the Kirunavaara mine.
  - Centre: about 67.835° N, 20.185° E, taken from the map, not from EGMS data.
- **Why:** LKAB's underground mining causes large, non-linear subsidence near Kiruna town. It is not seasonal and could dominate the errors of every model.
- **Reporting:** descriptive only. If it disagrees with the primary S1′ verdict, both are reported and the primary verdict stands.

**A4 — 2026-12-15, before any detector was run on EGMS data.** This fixes the H1 details
left open above and defines the detection benchmark.

*Unit.* A **segment-track**: one 100 m chainage segment as seen by one EGMS track. Its
series is the median, at each acquisition, of the baseline residuals of its
presumed-stable points. It qualifies if it has at least 3 such points.

*Presumed stable* uses EGMS attributes only, not our model results:
- temporal coherence ≥ 0.7, and
- |mean velocity − median velocity of the same track within the same 5 km block| ≤ 2 mm/yr, and
- |EGMS acceleration| ≤ 2 mm/yr², and
- for north_malmbanan, at least 3 km from the Kirunavaara mine (as in A3).

*Baseline fit and monitoring.*
- Baselines are fitted per point on acquisitions before **2024-01-01** (training).
- Detectors monitor acquisitions from 2024-01-01 on.
- The scale σ of each segment-track is 1.4826 × MAD of its training residual series, and z = residual / σ.

*Detectors.*
- **D1:** alarm when |z| ≥ h at two consecutive acquisitions with the same sign.
- **D2:** two-sided CUSUM on z with k = 0.5, alarm when either side ≥ h, then reset to 0.
- **D4:** D2 applied to the segment-track's residual series minus the median series of the other segment-tracks of the same track whose centres are 300–1,500 m away (at least 3 needed). σ is recomputed on this differenced series.

*Injections.*
- Into each qualifying segment-track, a copy gets a line-of-sight velocity change Δv starting at t₀: s(t) = Δv · (t − t₀) for t ≥ t₀, and 0 before.
- t₀ is drawn uniformly (seed 0) among monitoring acquisitions that leave at least 180 days of series after them.
- Δv ∈ {5, 10, 20, 40} mm/yr. **Δv = 10 mm/yr is the primary setting.**
- Because baselines are fitted before 2024 only, an injection adds exactly s(t) to the residual series.

*Metrics.*
- **Recall:** the share of injected copies with an alarm at or after t₀.
- **False alarms:** alarms on the uninjected series, with resets, during monitoring. They are counted per 100 km-yr: alarms ÷ (number of segment-tracks × 0.1 km × monitoring years) × 100. km counts each track separately.
- The threshold h is set separately for each baseline and detector so that recall = 0.8 at Δv = 10 mm/yr. If one cannot reach 0.8, both use the larger recall that both can reach, and this is reported.

*H1 test.*
- Primary comparison: **B1 vs B2′** (A2), detector D2, in **each region**.
- Statistic: FA(B1) − FA(B2′), with thresholds recalibrated inside each of 2,000 paired resamples of 5 km blocks.
- **Decision:**
  - "B2′ better" if the 95% CI lies above 0 in both regions.
  - "B1 better" if it lies below 0 in both.
  - Otherwise "mixed / no difference".
- **Reported descriptively:** B1 vs B2; D1 and D4; recall and detection delay against Δv.

*H2* (gap-aware B3) is deferred: B3 has not been built.

**A5 — 2026-12-15, before any H5 score or rank was computed.** Fixes H5 (descriptive).

*Seen before writing:* point counts and densities around the event (13 points within
100 m, about 410 points/km² there against about 4,000/km² beyond 300 m) and the list of
E6 segments near it. No time series or velocities were looked at.

*Definitions.*
- **Event zone:** E6 segments 131–136, the segments whose centres lie within 300 m of the event point (about 600 m of road).
- **Population:** every corridor segment in west_sweden. Each segment-track needs at least 3 points from the S1 population (coherence ≥ 0.6, within 50 m of the network).
- **Cut dates:** the 1st of each month from 2022-06 to 2023-09, plus 2023-09-22. Only acquisitions on or before the cut are used. Later cuts, up to 2025-11, are shown as context only.
- **Score S_v (velocity anomaly):**
  - Per point, the B1 velocity fitted on data up to the cut.
  - Per segment-track, the median of those velocities, minus the median over segment-tracks of the same track in the same 5 km block.
  - Segment score: the maximum over tracks of the absolute value.
- **Score S_r (recent departure):**
  - Per point, B1 fitted on data up to (cut − 182 days). Per segment-track, the median residual series, with σ = 1.4826 × MAD of its training residuals.
  - Score: |mean z| over acquisitions in the last 182 days before the cut (at least 3 needed).
  - Segment score: the maximum over tracks. Cuts from 2022-12 on.
- **Reported for each score and cut:**
  - the percentile rank (100 = highest score) of the best-ranked event-zone segment, and the median rank over the event zone
  - whether the best-ranked one is in the top 1% and top 5%

*Stated biases:*
- **Survivorship:** scatterers on destroyed ground are missing from the 2025 processing.
- **Look-ahead:** point selection and referencing used data up to 2025.
- **Max over tracks** favours segments seen by more tracks.
- **Best of 6 segments** favours the event zone: under no signal, its expected percentile is about 86, not 50.

This is a case study of one event, not a statistical test.

**A6 — 2026-12-18, before any H3′ alert comparison, any D5 model or the pre-2024 filter
was computed on EGMS data.** Fixes the open details of H3′ and adds a learned detector (D5)
and a look-ahead check for H1.

*Seen before writing:*
- the H1 (A4) and H5 (A5) results;
- how many segments are covered by more than one track of the same orbit direction: in
  west_sweden, 1,580 of 1,780 ascending and 1,619 of 1,774 descending segment-direction
  combinations have 2–3 tracks.

No alerts or velocities were compared across tracks, and no D5 output exists.

*Part 1 — H3′ (cross-track agreement), primary.*
- **Alerts:** on the A4 benchmark series (presumed stable, B1, uninjected), a segment-track
  is alerted if D2 raises any alarm during monitoring at the region's A4 operating threshold
  (recall 0.8 at Δv = 10 mm/yr).
- **Pairs:** ordered pairs of qualifying segment-tracks on the same 100 m segment, from
  different tracks with the same orbit direction.
- **Statistic:** the share of alerted segment-tracks whose partner is also alerted, over
  all ordered pairs.
- **Null:** alerts are shuffled among the paired segment-tracks of the same track and
  corridor kind (road/rail), 1,000 permutations, seed 0. One-sided p.
- **Rule:**
  - "supported" if p < 0.05 in both regions;
  - "not supported" if p ≥ 0.05 in both;
  - otherwise "mixed".
- **Sensitivity:** the same test, shuffling within track × kind × 5 km block.
- **Context:** pairs of opposite orbit direction, no sign.
- **How to read it, fixed now:**
  - Agreement above chance means some H1 "false alarms" are signal that two acquisition
    geometries share: real motion on ground called stable, or a shared artefact.
  - Agreement at chance means they are track-specific noise.

*Part 2 — H3′ secondary and descriptive.*
- **S_v alerts:**
  - Population: all corridor segment-tracks (S1 population, at least 3 points).
  - Velocity anomaly S_v as in A5, on the whole release.
  - Alert: the top 5% of |S_v| within each track.
  - Agreement also needs the same sign on both tracks.
  - Same test and strata as Part 1; Spearman correlation of S_v across same-direction pairs.
- **Confirmation rule (descriptive):**
  - Unit: a segment seen by ≥ 2 qualifying tracks of one orbit direction.
  - The unit alarms if at least k of its tracks alarm (D2, B1), for k = 1 and k = 2.
    Timing between tracks is ignored.
  - Injection: the same Δv·(t − t0) on every member track, from a common date t0. t0 is
    drawn uniformly (seed 0) from the members' monitoring dates that leave ≥ 180 days on
    every member.
  - Rates per 100 km of corridor per year. Report the operating points at recall 0.8 and
    the block-bootstrap CI of FA(k=1) − FA(k=2).

*Part 3 — look-ahead check for H1 (descriptive).*
- The A4 filter is repeated with velocity and acceleration fitted to acquisitions before
  2024 only:
  - velocity: B1;
  - acceleration: 2q from a + v·t + q·t² + annual sinusoid.
- Same thresholds; coherence is still EGMS's whole-release value.
- Report B1 D1 and D2 at recall 0.8, with block-bootstrap CIs, for both filters. The two
  select different series, so they are not compared by a paired test.

*Part 4 — D5, a learned detector.*
- **Model:**
  - A causal temporal convolutional network: a 1×1 input layer to width 32, then 5 residual
    blocks of two causal convolutions (kernel 3, dilations 1, 2, 4, 8, 16, GELU, dropout
    0.1), then a 1×1 output.
  - Input per acquisition:
    - z = residual / σ, with missing values set to 0, plus an observed flag;
    - log(1 + days since the previous acquisition / 12);
    - a gap flag (> 30 days);
    - a monitoring flag;
    - years since 2024-01-01 (0 before);
    - sin and cos of the day of year.
  - Output: per acquisition, the probability that a change has started.
- **Training data:**
  - A4 segment-track series (B1, presumed stable). Each sample is a fresh random copy:
    clean with probability 0.5; otherwise a ramp Δv·τ or an acceleration Δv·τ² (50/50),
    where τ is years since t0 (0 before).
  - |Δv| is log-uniform in 2–40, with a random sign.
  - t0 is uniform among observed monitoring acquisitions, excluding the last two.
  - Labels: 1 from t0 on, for injected copies.
  - Loss: binary cross-entropy over observed monitoring acquisitions.
- **Training:** AdamW (lr 1e-3, weight decay 1e-4), batch 128, 60 epochs, fixed. No early
  stopping, and no tuning on EGMS data.
- **Evaluation:**
  - Spatial 5-fold cross-validation inside each region. Folds are 5 km blocks of the
    segment (mean centre of its tracks), shuffled with seed 0 and dealt round-robin, so all
    tracks of a segment share a fold. Every series is scored by the model of the fold that
    excludes it.
  - The A4 series, injections (Δv ∈ {5, 10, 20, 40}, A4 t0) and metrics are unchanged.
  - Alarm: probability ≥ h at any monitoring acquisition, at or after t0 for recall. h is
    set so that recall = 0.8 at Δv = 10 mm/yr, as for D1/D2.
- **Metric for this comparison:** false-alarmed segment-tracks per 100 track-km-yr, i.e. at
  most one false alarm per series, for every detector. The A4 count rewards a detector with
  no reset.
- **Primary comparison:** FA(D2) − FA(D5), both on B1, paired 5 km block bootstrap with
  thresholds recalibrated in each of 2,000 resamples.
  - "D5 better" if the 95% CI lies above 0 in both regions.
  - "D2 better" if it lies below 0 in both.
  - Otherwise "mixed / no difference".
- **Descriptive:**
  - D1 under the same metric;
  - recall at Δv = 5, 20, 40; median delay;
  - the A4 counts for D1/D2;
  - transfer: one model trained on all of one region, scored on the other.
- **Stated in advance:**
  - D5 is trained on the change family the benchmark injects, so its result is an upper
    bound for change shapes it has not seen.
  - Training and test series share the 2024–25 period (different places, same time).
- **Implementation:** `src/tjale/dl/d5.py`, committed with this amendment. Bugs found after
  this commit are fixed and reported as implementation notes, as in A4.

**A7 — 2026-12-18, after the A6 results, before any A7 model was trained or any new change
shape was injected.** Robustness checks for D5. A6 found D5 far ahead of D2 (West Sweden 4.3
vs 88 false-alarmed segment-tracks per 100 track-km-yr at recall 0.8). A6 itself named two
reasons that number may be optimistic: D5 trains on the change family the benchmark
injects, and its training and test series share 2024–25. A7 tests both. Everything not
named here is as in A4 and A6: B1 series, presumed-stable filter, 5 km blocks, first-alarm
metric, paired block bootstrap with 2,000 resamples and recalibration in each.

*Part 1 — time-forward holdout (primary).*
- **D5-TF** is the A6 model and training recipe, trained only on data before 2024:
  - Baselines are refitted per point on acquisitions before 2023-01-01. Monitoring for
    training is 2023 only; every acquisition from 2024-01-01 is removed.
  - The same presumed-stable points as A4 are used (the EGMS whole-release filter, so the
    look-ahead stated in the H1 report applies to train and test alike).
  - Spatial folds as A6. A training series whose segment is in a test fold's blocks is
    left out of that fold's training set. Segments in no test block are used in all folds.
- **Scoring:** each fold's D5-TF model scores the unchanged A4 benchmark (baseline before
  2024, monitoring 2024–25, A4 injections) for the series of its fold. No D5-TF model sees
  any acquisition from 2024 or later in training.
- **Primary comparison:** FA(D2) − FA(D5-TF) at recall 0.8 for Δv = 10 mm/yr.
  - "D5 advantage survives" if the 95% CI is above 0 in both regions.
  - "D2 better" if it is below 0 in both.
  - Otherwise "does not survive in both regions".
- **Descriptive:** FA(D5-TF) next to the A6 D5, i.e. what the shared period was worth.

*Part 2 — change shapes D5 was not trained on (primary).*
- **Held-out shapes**, injected into the monitoring part of every A4 series from its A4 t0
  (τ = years since t0; d = LOS displacement in mm, positive towards the satellite; the
  sign is negative, i.e. away from the satellite, unless stated):
  - **step:** d = −S from t0 on; S ∈ {5, 10, 20}, primary 10.
  - **settlement:** d = −S·(1 − exp(−τ / 0.25)), consolidation with a 3-month time
    constant; S ∈ {5, 10, 20}, primary 10.
  - **seasonal:** d = +A·min(τ, 1)·cos(2π(t − mid-February)), an annual heave whose
    amplitude grows to A over one year, peak uplift in mid-February;
    A ∈ {2.5, 5, 10}, primary 5.
  - The A4 ramp (Δv = 10) is scored in the same way as a reference.
- **Detectors:** D1, D2 and the A6 D5 (seed 0, out-of-fold); D5-TF descriptively.
- **Primary comparison, per held-out shape at its primary size:** recall(D5) − recall(D2)
  at a matched false-alarm budget of 10 false-alarmed segment-tracks per 100 track-km-yr.
  - For each detector, the threshold is the most sensitive one whose false-alarm rate is
    at most 10. It is recalibrated in each bootstrap resample.
  - Per shape: "D5 better" if the 95% CI is above 0 in both regions, "D2 better" if it is
    below 0 in both, otherwise "mixed / no difference".
  - The budget of 10 is a fixed choice, not tuned. It lies within the range every detector
    reaches in both regions.
- **Descriptive:**
  - recall per shape and size at each detector's A4 operating point (recall 0.8 on the
    ramp);
  - recall against false-alarm curves per shape;
  - median delay at the primary sizes.

*Part 3 — D5 under the 2-of-n confirmation rule (descriptive).*
- Units and the common t0 per unit are as in the A6 confirmation rule. Build units from
  the A4 series.
- Report false-alarmed units per 100 km of corridor per year at recall 0.8 (Δv = 10) for
  D2 and D5, with the rule "any track" (k = 1) and "2 of n" (k = 2).

*Part 4 — training-seed variability (descriptive).*
- Repeat the A6 cross-validation with two more training seeds (fold assignment unchanged).
- Report FA(D5) at recall 0.8 for each seed, and for seed 0 as a reproduction of A6 (GPU
  training need not be bit-identical).

*How the result will be used.* If parts 1 and 2 both favour D5 (D5 better, or no worse, on
every held-out shape), the README may recommend D5 over D2 on this benchmark. Otherwise the
README reports D5's advantage only for the change family it was trained on, and only for
the period it shares with training (or not at all, if part 1 fails).

*Implementation:* `src/tjale/dl/a7.py`, committed with this amendment. Bugs found after this
commit are fixed and reported as implementation notes, as in A4.

**A8 — 2026-12-24, before any forecast model was fitted to or scored on segment-track
series.** Fixes the open details of H4′ (forecast within the release).

*Seen before writing:*
- S1: per-point 2025 errors of B0, B1, B2 and B2′ (median MAE 3.35–3.95 mm; B0 and B1 about
  equal). So the simple models' rough level on 2025 is known.
- A6 and A7: detector results on presumed-stable residual series in 2024–25. A learned model
  that shares the test period looked far better than one trained only on earlier data.
- Counts only, for this amendment: 7,547 segment-tracks in west_sweden and 5,138 in
  north_malmbanan, no missing values, 41–44 acquisitions in 2025 per track in west_sweden
  and 25–26 at Kiruna (June–October only).

No learned forecaster exists, and no forecast has been scored on segment medians.

*Changes from H4′ as first written:*
- **B2 is dropped.** It needs the weather of the forecast period, which is not known in
  advance, so it is not a forecast. S1 also found it no better than B1.
- **"Cluster" means motion class** (below). The clustering step was never built.

*Unit and data.*
- A segment-track, as in A4, but from **all** corridor points with coherence ≥ 0.6 (the S1
  population, at least 3 points), not only the presumed-stable ones.
- Its series is the median over its points, after subtracting from each point its own mean
  before 2022-10-01.
- σ = 1.4826 × MAD of the B1 residuals before the forecast origin, at least 0.5 mm.

*Forecasts.* An origin is a date. A model may use only acquisitions before it.
- **Test:** origin 2025-01-01, every acquisition in 2025. **This is the only use of 2025.**
- **Hindcast:** origin 2024-01-01, every acquisition in 2024. Used for every choice below.

*Simple models,* fitted per segment-track on data before the origin:
- **P:** the median of the last 5 acquisitions.
- **B0:** straight line. **B1:** straight line + annual sinusoid.
- **B1L:** B1 shifted by its mean residual over the last 5 acquisitions.

*Learned model (TCN), one per region, trained across all its segment-tracks.*
- **Encoder:** the D5 architecture (width 32, five residual blocks of two causal
  convolutions, kernel 3, dilations 1–16, GELU, dropout 0.1). Input per acquisition before
  the origin: the B1 residual / σ, an observed flag, log(1 + gap days / 12), a gap flag
  (> 30 days), years before the origin, sin and cos of the day of year. The state at the
  last acquisition before the origin summarises the history.
- **Decoder:** two hidden layers of 64 units. Input per target date: that state; the B1
  velocity and seasonal coefficients / σ; the lead time in years and as log(1 + days / 12);
  sin and cos of the target day of year; the differences P − B1, B0 − B1 and B1L − B1 at
  that date / σ, clipped to ±20. Output: three weights on those differences and a
  correction g.
- **Forecast:** B1 + σ · (Σ weight × difference + g). The last layer starts at zero, so an
  untrained model equals B1.
- **Training:** each sample is one segment-track and one origin, drawn uniformly from the
  first of each month from 2022-10-01 to one month before the cutoff. Targets are the
  acquisitions in the next 366 days **and before the cutoff**. The cutoff is 2024-01-01 for
  the hindcast and 2025-01-01 for the test. Loss: mean absolute error in units of σ. AdamW
  (lr 1e-3, weight decay 1e-2), batch 256; one epoch is one random origin per
  segment-track. The forecast is the mean over 3 training seeds.
- **Epochs:** the one of {5, 10, 20, 40, 80} with the lowest hindcast error in that region.
  The model is then retrained with the later cutoff for that many epochs. Nothing else is
  tuned.

*Metric.* MAE (mm) per segment-track over the target year, averaged within 5 km blocks, then
over blocks; 2,000 block-bootstrap resamples; paired differences. As in S1.

*Primary comparison:* the TCN against **the simple model with the lowest hindcast error in
that region**, on 2025.
- Per region, the S1 rule: "negligible" if the difference is under 0.1 mm; otherwise "better"
  if the 95% CI excludes 0; otherwise "no detectable difference".
- "TCN better" or "simple model better" if that is the result in both regions; "no material
  difference" if it is negligible or not detectable in both; otherwise "mixed".

*Secondary: H4′ as first written.* The same rule for the TCN against B1. H4′ says that
linear + seasonal is not beaten by a material margin, so it is "not supported" if the TCN is
better than B1 in both regions, "supported" if in neither, otherwise "mixed".

*Prediction intervals (descriptive).*
- 90% intervals, forecast ± q·σ, for every model. q is the finite-sample 90% quantile of
  |error| / σ in the hindcast, per region, model and lead time (0–90, 91–180, 181–270,
  271–366 days). A lead-time bin with under 200 hindcast errors uses the quantile over all
  bins.
- Report coverage, mean width and the interval score on 2025. Coverage between 85% and 95%
  is called calibrated. Errors are correlated in space and time and 2025 may differ from
  2024, so there is no coverage guarantee.

*Also descriptive.*
- **Motion class,** from data before 2025 only, relative to the median of the same track in
  the same 5 km block: "non-linear" if |acceleration| > 2 mm/yr² (2q from a line + quadratic
  + sinusoid); else "trending" if |B1 velocity| > 2 mm/yr; else "stable". H4 expected gains
  mostly in the non-linear class.
- Errors by lead time.
- Rolling origins: the first of each month, January–October 2025, targets in the next 90
  days. Inputs and simple models are updated to each origin; the TCN's weights are not.
- Each training seed on its own.
- Kiruna without segments within 3 km of the Kirunavaara mine (as in A3).
- A reference that is **not** a forecast: the error of a straight line fitted to each
  segment-track's own 2025 data. It shows how much of the error is scatter that no smooth
  forecast could remove.

*Stated limits.* One release: EGMS processed 2021–2025 together, so every model benefits
from processing that saw 2025. This tests forecasting inside a release, not across releases.

*How the result will be used.* The README may recommend the learned forecaster only if the
primary comparison says "TCN better". Whatever the outcome, both comparisons are reported.

*Implementation:* `src/tjale/dl/forecast.py`, committed with this amendment. Bugs found after
this commit are fixed and reported as implementation notes, as in A4.
