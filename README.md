# Tjäle

**Season-aware, release-aware screening of EGMS ground motion along Swedish transport corridors.**

*Tjäle* is Swedish for frozen ground. This project ranks stretches of Swedish rail and road by how
anomalous their ground motion is in the [European Ground Motion Service](https://land.copernicus.eu/en/products/european-ground-motion-service)
(EGMS, Sentinel-1 InSAR). It is evaluated the way a screening tool would be used: alarms per
100 km of network per year, lead time, and whether alerts survive into the next EGMS release.

> **Status: in progress (started December 2026).** Only what is marked *built* below exists.

| Component | Status |
|---|---|
| EGMS archive API client (search, download, manifest) | built; tested against a mocked API, not yet the real one (archive login broken since Dec 2026) |
| Stopgap reader for the EGMS Explorer's map data (latest release, L2B) | built; checked against values the Explorer shows; both regions fetched |
| Ingest: EGMS CSV → point table + long time-series table (Parquet) | built; tested on synthetic files, real schema not yet checked |
| Corridor network (OpenStreetMap) and 100 m chainage segments (dual carriageways and double track merged) | built; West Sweden 2,081 segments, Malmbanan/Kiruna fetched |
| SMHI temperature, precipitation, snow depth; freezing/thawing degree-days | built and fetched (2015–2026) |
| Data audit: acquisition dates, winter gaps, revisit changes, points per km | built; run on both regions ([West Sweden](reports/audit_west_sweden_2020-2025_L2B.md), [Kiruna](reports/audit_north_malmbanan_2020-2025_L2B.md)) |
| Seasonal baselines B0, B1 (+ sinusoid), B2 (+ SMHI weather), B2′ (sinusoid + weather anomalies), per point | built; S1 and confirmatory S1′ run |
| Pre-registration of hypotheses and decision rules | written, amendments A1–A6 (`PREREGISTRATION.md`, hash log in `reports/prereg_hash.txt`) |
| Synthetic-change benchmark; detectors D1 (robust z), D2 (CUSUM), D4 (neighbour-differenced CUSUM) | built and run on both regions; H1: weather baselines do not help |
| **D5: learned detector (PyTorch causal TCN), GPU training; robustness checks (A7)** | built and run on both regions. Spatial CV: fewer false alarms than D2. Time-forward holdout: the advantage does not survive |
| H3′: cross-track agreement of alerts; 2-of-n confirmation rule | built and run on both regions |
| Stenungsund 2023 retrospective (pseudo-vintage, descriptive) | done |
| Screening layer (GeoParquet/GeoJSON), read-only FastAPI, MapLibre map (`docs/map`) | built; layer exported for both regions |
| `tjale run-all`, CI (lint + tests on synthetic data), CPU/GPU Dockerfiles | built; CI runs once the repository is on GitHub; Dockerfiles not yet built or tested |
| QC thresholds sensitivity table, gap-aware baseline B3 (H2), clustering | planned |
| Release-to-release analysis (H3), vintage-honest Stenungsund test | planned; needs the EGMS archive |

## Why

In September 2023 a quick-clay landslide destroyed part of the E6 at Stenungsund. Settlement
on that stretch is visible in EGMS before the failure. The data covers millions of points, and
nothing ranks them for an engineer. Tjäle tries to do that ranking, and to measure honestly how
well it works.

## Results so far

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
.venv\Scripts\tjale h5                                      # Stenungsund case study
.venv\Scripts\tjale export --region west_sweden --region north_malmbanan     # screening layer
```

Once the data is fetched, `tjale run-all` runs every step after the fetch (add `--fetch` to
fetch as well). D5 trains in about 30 s per fold on a laptop RTX 4060 and also runs on a CPU.

### Screening layer, API and map

`tjale export` writes one row per 100 m segment: its velocity anomaly, its rank in the region
and whether two same-direction tracks confirm it. The rows go to
`data/processed/screening_<region>_<release>.parquet` and `docs/map/screening_<region>.geojson`.

- `tjale serve` serves the layer at `http://127.0.0.1:8000` (`/segments?bbox=…`,
  `/segments/{id}`, `/points/{pid}/series`, `/health`; docs at `/docs`).
- `docker compose -f docker/compose.yaml up` serves the same from a container.
- Open the map with `python -m http.server --directory docs/map`, or from GitHub Pages.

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
- Road and rail geometry © OpenStreetMap contributors, ODbL. The segment geometry in
  `docs/map/*.geojson` derives from it and is available under the ODbL.
- Meteorological observations © SMHI (Swedish Meteorological and Hydrological Institute),
  open data. Stations are coastal or outside the region, so inland winters are likely
  underestimated; a gridded product (ERA5-Land) is planned.

## Licence

MIT (code). Data keep their own licences.
