# Tjäle

**Season-aware, release-aware screening of EGMS ground motion along Swedish transport corridors.**

*Tjäle* is Swedish for frozen ground. This project ranks stretches of Swedish rail and road by how
anomalous their ground motion is in the [European Ground Motion Service](https://land.copernicus.eu/en/products/european-ground-motion-service)
(EGMS, Sentinel-1 InSAR). It is evaluated the way a screening tool would be used: alarms per
100 km of network per year, lead time, and whether alerts survive into the next EGMS release.

> **Status: in progress (December 2026).** Only what is marked *built* below exists.
> Overview with figures, an interactive map and
> [forecasts you can check against 2025](https://kamalsky-dev.github.io/tjale/forecast/):
> **https://kamalsky-dev.github.io/tjale/**

## Findings at a glance

Every hypothesis and decision rule was written down and hashed before the analysis it
governs ([PREREGISTRATION.md](PREREGISTRATION.md)). Most of the hypotheses were not supported.
Those results are reported in the same way as the ones that were.

| Question | What the data says | Outcome |
|---|---|---|
| Do weather-driven baselines (SMHI frost and thaw) fit corridor motion better than a plain annual sinusoid? (S1, S1′) | No. The sinusoid is as good; the weather-anomaly model is worse by 0.18 mm at Malmbanan. | **Not supported** |
| Do weather baselines cut false alarms at equal recall? (H1) | No, in either region. | **Not supported** |
| How many false alarms does a standard detector raise on stable ground? | At recall 0.8 for a 10 mm/yr change: about 80–100 per 100 track-km-yr in West Sweden and 10–15 at Kiruna. The median delay is 7–12 months. | Measured |
| Are those false alarms real ground motion, seen on a second track? (H3′) | No: agreement with an overlapping track is at chance (p = 0.50). They are noise specific to one track. | **Not supported** |
| Does requiring two tracks to agree help? | It halves the false alarms in West Sweden at the same recall (55 → 30 per 100 corridor-km-yr; 95% CI of the drop 17–34). | **Works** (descriptive) |
| Do velocity anomalies agree across tracks? | Yes, at about 10× chance. | **Works** |
| Does a learned detector (D5, PyTorch TCN) beat the CUSUM? Spatial cross-validation (A6) | Yes on paper: 4.3 vs 88 false alarms (West Sweden), 1.1 vs 10.5 (Kiruna). | Supported, but see the next row |
| The same detector trained only on data from before the test period (A7) | No: 114 vs 88, and 49 vs 10.5. The A6 result came from training on the same period. | **Did not hold** |
| Can a learned model forecast the next year better than a line plus an annual sinusoid? (H4′, A8) | Not by a margin that matters. Mean error over 2025: 1.70 vs 1.76 mm (West Sweden) and 2.47 vs 2.50 mm (Kiruna). It gains 0.2–0.3 mm on the few segments with non-linear motion (descriptive). | **No material difference** (as H4′ expected) |
| Stenungsund 2023 landslide: was the area anomalous before the failure? (H5, descriptive) | An E6 segment next to the slide ranks in the top 0.2% from mid-2022. The signal is steady settlement, not an acceleration, and the pseudo-vintage design is biased. | Suggestive only |
| Do alerts persist from one EGMS release to the next? Do forecasts hold against the next release? Lead time with true vintages? (H3, H4) | Not tested. The EGMS archive login has been broken since early December 2026, so only one release is available. | **Not done** |

**The main lesson:** for learned detectors on InSAR time series, spatial block
cross-validation is not enough. The test period has to come after the training period.

## Engineering

- **Reproducible:** one command (`tjale run-all`) reruns every report from the fetched data.
- **Served model:** the trained PyTorch detector runs behind a FastAPI endpoint (`POST /score`).
- **Containers:** a CPU image for the API, built and tested in CI on every push, and a GPU image
  for training, which reproduced the reported D5 results on an RTX 4060 laptop.
- **Scope:** a research prototype. It is not hosted and has not run on a server or cluster.

Usage: [Screening layer, API and map](#screening-layer-api-and-map).

## Not verified or not working

- The official EGMS archive client is tested only against a mocked API.
- Ingest of the official CSV schema is untested on real files.
- The GPU image has run on one laptop GPU (Docker Desktop, WSL 2), not on a GPU server.
- The API has only run locally and in CI. It is not hosted anywhere.
- All change injections are synthetic.
- The 2025 forecasts are tested inside one EGMS release, which was processed with 2025 already
  included. How they would do against the next release is unknown.
- The "presumed stable" filter uses whole-release EGMS attributes (look-ahead; checked in A6).

## Components

| Component | Status |
|---|---|
| EGMS archive API client (search, download, manifest) | built; tested against a mocked API, not yet the real one (archive login broken since Dec 2026) |
| Stopgap reader for the EGMS Explorer's map data (latest release, L2B) | built; checked against values the Explorer shows; both regions fetched |
| Ingest: EGMS CSV → point table + long time-series table (Parquet) | built; tested on synthetic files, real schema not yet checked |
| Corridor network (OpenStreetMap) and 100 m chainage segments (dual carriageways and double track merged) | built; West Sweden 2,081 segments, Malmbanan/Kiruna fetched |
| SMHI temperature, precipitation, snow depth; freezing/thawing degree-days | built and fetched (2015–2026) |
| Data audit: acquisition dates, winter gaps, revisit changes, points per km | built; run on both regions ([West Sweden](reports/audit_west_sweden_2020-2025_L2B.md), [Kiruna](reports/audit_north_malmbanan_2020-2025_L2B.md)) |
| Seasonal baselines B0, B1 (+ sinusoid), B2 (+ SMHI weather), B2′ (sinusoid + weather anomalies), per point | built; S1 and confirmatory S1′ run |
| Pre-registration of hypotheses and decision rules | written, amendments A1–A8 (`PREREGISTRATION.md`, hash log in `reports/prereg_hash.txt`) |
| Synthetic-change benchmark; detectors D1 (robust z), D2 (CUSUM), D4 (neighbour-differenced CUSUM) | built and run on both regions; H1: weather baselines do not help |
| **D5: learned detector (PyTorch causal TCN), GPU training; robustness checks (A7)** | built and run on both regions. Spatial CV: fewer false alarms than D2. Time-forward holdout: the advantage does not survive |
| **Forecasting (A8): four simple models and a learned one (PyTorch causal TCN encoder, MLP decoder), 90% conformal intervals** | built and run on both regions. No material gain over the line + sinusoid |
| Interactive forecast page (`docs/forecast`): every segment-track, forecast against measured 2025 | built |
| H3′: cross-track agreement of alerts; 2-of-n confirmation rule | built and run on both regions |
| Stenungsund 2023 retrospective (pseudo-vintage, descriptive) | done |
| Screening layer (GeoParquet/GeoJSON), FastAPI, MapLibre map (`docs/map`) | built; layer exported for both regions |
| Scoring endpoint `POST /score`: runs the trained D5 detector on one segment | built; equals the benchmark pipeline on 480 real segments (largest difference 3e-7). Prototype only, see A7 |
| `tjale run-all` (every report from fetched data), CI (lint, tests on synthetic data, Docker build), CPU/GPU Dockerfiles | run-all and CI built and run; CPU image built and smoke-tested on Linux in CI; GPU image built in CI and run on an RTX 4060 laptop: the full D5 training in the container (PyTorch 2.5.1) reproduced every result in the [D5 report](reports/d5_detector_2020-2025.md), which came from PyTorch 2.11 on Windows |
| QC thresholds sensitivity table, gap-aware baseline B3 (H2), clustering | planned |
| Release-to-release analysis (H3), vintage-honest Stenungsund test | planned; needs the EGMS archive |

## Why

In September 2023 a quick-clay landslide destroyed part of the E6 at Stenungsund. Settlement
on that stretch is visible in EGMS before the failure. The data covers millions of points, and
nothing ranks them for an engineer. Tjäle tries to do that ranking, and to measure honestly how
well it works.

## Results in detail

All hypotheses and decision rules are in [PREREGISTRATION.md](PREREGISTRATION.md). Each
version was hashed before the analysis it governs; the hashes and UTC times are in
[reports/prereg_hash.txt](reports/prereg_hash.txt). What git history can and cannot show:

- **Amendment A4 onwards:** each amendment is its own commit, made before the commit with
  the results it governs. You can check this with `git log`.
- **The original document and A1–A3:** hashed before the S1 analyses (see the hash log) but
  committed together with the S1 results on 15 Dec. For S1 and S1′ the hash log is the
  only record of the order.

- **Seasonal baselines (S1, S1′).** A plain annual sinusoid predicts held-out 2025 data as
  well as weather-driven models. On Malmbanan the weather-anomaly model was worse by 0.18 mm
  (confirmatory). The weather signal on corridor scatterers is below the noise (about 3.5 mm).
  [West Sweden](reports/s1_baselines_west_sweden_2020-2025.md),
  [Malmbanan](reports/s1_baselines_north_malmbanan_2020-2025.md).
- **False alarms (H1).** At equal recall, weather baselines give no fewer false alarms
  than the sinusoid in either region. At recall 0.8 for a 10 mm/yr velocity change, the
  detectors raise about 80–100 false alarms per 100 track-km-yr in West Sweden and 10–15 at
  Kiruna. Their median delay is 7–12 months. [Report](reports/h1_detection_2020-2025.md).
- **A learned detector (D5, PyTorch), and why its headline number does not hold.** A small
  causal temporal convolutional network (31k parameters) reads each segment-track's residual
  series acquisition by acquisition. It was trained on the GPU with synthetic changes
  injected into real stable series.
  - **Spatial cross-validation (A6):** every 5 km block was scored by a model that never
    saw it. At recall 0.8 for a 10 mm/yr change, it flags far fewer stable segment-tracks
    than the CUSUM: West Sweden 4.3 vs 88 per 100 track-km-yr, Kiruna 1.1 vs 10.5.
    Pre-registered verdict: D5 better. Other training seeds give 4.9–5.3 and 0.4–0.6.
  - **Time-forward holdout (A7):** the same recipe, trained only on data from before 2024,
    does worse than the CUSUM. West Sweden: 114 vs 88 (95% CI of the difference includes 0).
    Kiruna: 49 vs 10.5 (D2 better). Pre-registered verdict: the advantage does not survive.
  - **Why (post-hoc check):** the time-forward model's false alarms are not bunched beyond
    its one training year. Its scores on stable series are already high in 2024. The
    cross-validated model had learned how residuals behave in 2024–25 from other places
    in the same period, and a monitoring system never has that in advance.
  - **Change shapes it was not trained on (A7):** at a matched false-alarm budget, the A6
    model beats D2 on settlement and seasonal heave and ties on steps. That is the model
    that shares the test period, so this does not rescue it. The time-forward model
    trails D2 on almost every shape.
  - **What this shows:** for InSAR time series, spatial block cross-validation is not
    enough; the test must also come later in time than the training data.
  [A6 report](reports/d5_detector_2020-2025.md), [A7 report](reports/a7_d5_robustness_2020-2025.md).
- **Forecasting 2025 (H4′, A8).** Every model saw only acquisitions from before 2025 and forecast
  the whole year for 12,685 segment-tracks. All choices were made on a rehearsal one year
  earlier (train before 2024, forecast 2024); 2025 was used only for the final score.
  - **Result:** the learned model's mean error is 1.70 mm against 1.76 mm for the line +
    sinusoid in West Sweden, and 2.47 against 2.50 mm at Kiruna. Differences under 0.1 mm were
    declared negligible in advance. Pre-registered verdict: no material difference.
  - **For scale:** simply repeating the last level misses by 2.7 and 5.2 mm. A line fitted to
    each series' own 2025 data still misses by 1.3 and 1.6 mm, so much of the error is scatter.
  - **Where the learned model helps (descriptive):** on the 574 segment-tracks with clearly
    non-linear motion it is 0.25 mm better in West Sweden (95% CI includes 0) and 0.31 mm
    better at Kiruna (CI excludes 0).
  - **Uncertainty:** the learned model's 90% intervals, calibrated on 2024, held 90% of the
    2025 measurements in West Sweden and 95% at Kiruna, where they are a little too wide.
  [Report](reports/a8_forecast_2020-2025.md), [interactive page](https://kamalsky-dev.github.io/tjale/forecast/).
- **Are the false alarms real motion? (H3′, cross-track agreement.)** No. On ground that
  two overlapping tracks of the same orbit direction both see, D2 false alarms on one track
  coincide with alarms on the other no more often than chance: 18% against a shuffled
  18% in West Sweden, p = 0.50; Kiruna has too few alarms to tell. They are
  track-specific noise. Velocity anomalies are a different story: 65% of a track's top-5%
  segments in West Sweden are also top 5%, same sign, on the other track (10× chance).
  - **As a filter:** requiring two tracks halves the false alarms at the same recall,
    from 55 to 30 per 100 km of corridor per year in West Sweden (difference 24, 95% CI
    17–34).
  - **Look-ahead check:** choosing the stable points from pre-2024 data only leaves D2
    unchanged (104 vs 103) but raises D1 from 82 to 142.
  [Cross-track report](reports/h3_cross_track_2020-2025.md),
  [look-ahead check](reports/h1_lookahead_2020-2025.md).
- **Stenungsund (H5, descriptive).** An E6 segment next to the 2023 slide ranks in the top
  0.2% of 1,857 corridor segments by velocity anomaly from mid-2022. It is a steady
  −16 mm/yr LOS anomaly on one track, not an acceleration, and it continues after the failure.
  Scatterers on the failed ground are missing from this processing.
  [Report](reports/h5_stenungsund.md).

![D5 under spatial and time-forward validation](reports/figures/a7_d5_robustness_2020-2025.png)

![Forecast error over 2025 by kind of motion](reports/figures/a8_forecast_2020-2025.png)

![Stenungsund case study](reports/figures/h5_stenungsund.png)

## Things that break naive ML on EGMS (and how Tjäle treats them)

1. **Line of sight, not vertical.** Ascending and descending tracks are different measurements.
   Series are never mixed across tracks.
2. **Releases are vintages.** Each EGMS release re-processes its whole five-year window, and
   values change. Lead-time claims only use releases that were public at the time
   ([config/releases.yaml](config/releases.yaml)). For example, the 2018–2022 release was
   published on 25 Oct 2023, a month *after* the Stenungsund landslide.
3. **Phase ambiguity.** Phase wraps every λ/2 ≈ 28 mm; jumps of that size are often artefacts.
4. **Winter gaps.** Snow removes most winter acquisitions in Sweden. Frost heave happens mostly
   inside those gaps.
5. **Changing sampling.** Revisit went from 6 to 12 days after Sentinel-1B failed (Dec 2021)
   and back to 6 days with Sentinel-1C in 2025. At Kiruna, EGMS has acquisitions only from
   June to October, so it cannot see the frozen season at all.
6. **RMSE is fit, not accuracy.** EGMS RMSE is the residual against EGMS's own temporal model.

## Getting started

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev,api]"
# D5 needs PyTorch; for an NVIDIA GPU install the CUDA build first, e.g.
# .venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install -e ".[dl]"
.venv\Scripts\python -m pytest
```

### Reproduce the results

Every result in `reports/` came from this sequence, run once per region (`west_sweden`,
`north_malmbanan`). It needs no account. Fetching EGMS series takes about an hour per region,
because requests are spaced out and run one at a time.

```powershell
.venv\Scripts\tjale network fetch --region west_sweden      # OSM rail and major roads
.venv\Scripts\tjale segments --region west_sweden           # reference lines, 100 m segments
.venv\Scripts\tjale meteo --region west_sweden              # SMHI stations, degree-days
.venv\Scripts\tjale explorer fetch --region west_sweden --buffer 50 --event-radius 1000 --yes
.venv\Scripts\tjale audit --region west_sweden --release 2020-2025
.venv\Scripts\tjale s1 --region west_sweden                 # baseline check S1 / S1'
# after both regions are fetched:
.venv\Scripts\tjale detect --region west_sweden --region north_malmbanan     # H1 benchmark
.venv\Scripts\tjale lookahead --region west_sweden --region north_malmbanan  # A6 check
.venv\Scripts\tjale h3 --region west_sweden --region north_malmbanan         # H3' cross-track
.venv\Scripts\tjale d5 --region west_sweden --region north_malmbanan         # D5 (PyTorch)
.venv\Scripts\tjale a7 --region west_sweden --region north_malmbanan         # D5 robustness
.venv\Scripts\tjale forecast --region west_sweden --region north_malmbanan   # A8 forecasts (PyTorch)
.venv\Scripts\tjale h5                                      # Stenungsund case study
.venv\Scripts\tjale export --region west_sweden --region north_malmbanan     # screening layer
```

**One command:** `tjale run-all --fetch` does all of the above for both regions. Without
`--fetch` it reruns every analysis from data already fetched, in about 30 minutes on a laptop
with an RTX 4060 (D5 also trains on a CPU, more slowly). A few reports carry dated notes added
by hand after they were generated; a rerun drops those notes (git keeps them). A full rerun on
21 Dec 2026 reproduced every reported number and verdict; only GPU rounding in training
losses and the last digit of a few bootstrap intervals differed. A8 was added on 24 Dec and is
not part of that check; running it twice gave the same choices and verdicts, and no reported
number changed by more than 0.004. The post-hoc
A7 diagnostic runs separately: `python scripts/a7_posthoc_timing.py west_sweden north_malmbanan`.

### Screening layer, API and map

`tjale export` writes one row per 100 m segment: its velocity anomaly, its rank in the region
and whether two same-direction tracks confirm it. The rows go to
`data/processed/screening_<region>_<release>.parquet` and `docs/map/screening_<region>.geojson`.

- `tjale serve` serves the layer at `http://127.0.0.1:8000` (`/segments?bbox=…`,
  `/segments/{id}`, `/points/{pid}/series`, `/health`; docs at `/docs`).
- `POST /score` runs the trained D5 detector on one segment: a list of dates and, for each of
  at least three points, the displacements in mm. It returns the change probability per
  acquisition, whether the alarm threshold was crossed, and when. It needs the `dl` extra but
  no EGMS download: the weights (134 kB per region) and their model cards are in
  `src/tjale/dl/weights/`, written by `tjale export-model`.
  **It is a demonstration of serving, not a monitoring service:** the detector's advantage did
  not survive the time-forward test (A7), and every response says so.
- `docker compose -f docker/compose.yaml up` serves the same from a container (CPU). CI builds
  this image on Linux and checks that a synthetic segment alarms with a 40 mm/yr change and
  stays silent without one (`python scripts/smoke_api.py` does the same against any server).
- Open the map with `python -m http.server --directory docs/map`, or on
  [GitHub Pages](https://kamalsky-dev.github.io/tjale/map/).

### Where the EGMS data comes from (provisional)

Since early December 2026 the official EGMS archive download fails for signed-in users: the
Explorer's session check loops. Until that is fixed, `tjale explorer fetch` reads the
**latest release only** (labelled 2020–2025) from the endpoints the public Explorer map uses.

It indexes every Calibrated (L2B) point in the region from the map tiles (position and mean
velocity). It then fetches attributes and full time series for points within 50 m of the
corridors and 1 km of the Stenungsund slide. The output has the same columns as the
official CSV files.

These endpoints are undocumented and may change. Requests are spaced, run one at a time
and are cached. See `src/tjale/io/egms_explorer.py` for the format notes. With only one
release, the release-to-release analysis waits for the archive.

### Official archive route (once it works again)

1. Create a free account on the [Copernicus Land Monitoring Service](https://land.copernicus.eu)
   and generate a personal **CLMS API token** (a JSON service key).
2. Save it **outside this repository**, e.g. `%USERPROFILE%\.config\tjale\egms_token.json`, or
   point the `EGMS_TOKEN_FILE` environment variable at it. Never commit it.
3. Search first, to see what a download would cost, then download and ingest:

```powershell
.venv\Scripts\tjale egms list releases
.venv\Scripts\tjale egms search --region west_sweden --release 2019-2023
.venv\Scripts\tjale egms download --region west_sweden --release 2019-2023
.venv\Scripts\tjale egms ingest --release 2019-2023 --region west_sweden
```

Files downloaded by hand from the [EGMS Explorer](https://egms.land.copernicus.eu) can go into
`data\raw\egms\<release>\L2B\` (keep the original file names); then run
`tjale egms ingest --release <release>` without `--region`. The archive client is tested
against a mocked API only.

`tjale releases --before 2023-09-23` lists the releases an analyst could have used on a
given day.

## Data and attribution

- EGMS © European Union, Copernicus Land Monitoring Service. API usage follows the official
  [copernicus-land/egms-api](https://github.com/copernicus-land/egms-api) notebook. Data
  currently comes from the EGMS Explorer's map endpoints (see above), not the product files.
- `docs/forecast/data` holds segment medians computed from EGMS time series, with our forecasts.
- Road and rail geometry © OpenStreetMap contributors, ODbL. The segment geometry in
  `docs/map/*.geojson` derives from it and is available under the ODbL.
- Meteorological observations © SMHI (Swedish Meteorological and Hydrological Institute),
  open data. Stations are coastal or outside the region, so inland winters are likely
  underestimated; a gridded product (ERA5-Land) is planned.

## Licence

MIT (code). Data keep their own licences.
