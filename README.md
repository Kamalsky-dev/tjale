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
| Stopgap reader for the EGMS Explorer's map data (latest release, L2B) | built; checked against values the Explorer shows; West Sweden fetched |
| Ingest: EGMS CSV → point table + long time-series table (Parquet) | built; tested on synthetic files, real schema not yet checked |
| Corridor network for West Sweden (OpenStreetMap) | built and fetched |
| Chainage segments: one reference line per corridor (dual carriageways and double track merged), 100 m bins | built; 2,081 segments for West Sweden |
| SMHI temperature, precipitation, snow depth; freezing/thawing degree-days | built and fetched (2015–2026) |
| Data audit: acquisition dates, winter gaps, revisit changes, points per km | built; run on real West Sweden data (2025 release, 165k corridor points, 6 tracks) |
| Seasonal baselines B0 (linear), B1 (+ sinusoid), B2 (+ SMHI weather), B2′ (sinusoid + weather anomalies vs. 2010–2020 climatology), per point | built; held-out checks run (`reports/s1_baselines_*.md`): West Sweden S1 (B2 vs B1 negligible) and confirmatory S1′ on Malmbanan (sinusoid beats B2′ by 0.18 mm) |
| Pre-registration of hypotheses and decision rules | written (`PREREGISTRATION.md`, hash log in `reports/prereg_hash.txt`) |
| QC thresholds sensitivity table, gap-aware baseline B3 | planned (next) |
| Synthetic-anomaly benchmark and detectors D1 (robust z), D2 (CUSUM), D4 (neighbour-differenced CUSUM) on 100 m segment-tracks | built and run on both regions (`reports/h1_detection_2020-2025.md`); H1: no difference between weather and sinusoid baselines |
| Stenungsund 2023 retrospective (pseudo-vintage, descriptive) | done (`reports/h5_stenungsund.md`) |
| Release-to-release analysis | planned |
| Docker, API, map | planned |

## Why

In September 2023 a quick-clay landslide destroyed part of the E6 at Stenungsund. Settlement
on that stretch is visible in EGMS before the failure. The data covers millions of points, and
nothing ranks them for an engineer. Tjäle tries to do that ranking, and to measure honestly how
well it works.

## Results so far

All hypotheses and decision rules are in [PREREGISTRATION.md](PREREGISTRATION.md). Each
amendment was hashed before the analysis it governs ([reports/prereg_hash.txt](reports/prereg_hash.txt)).

- **Seasonal baselines (S1, S1′).** A plain annual sinusoid predicts held-out 2025 data as
  well as weather-driven models. On Malmbanan the weather-anomaly model was worse by 0.18 mm
  (confirmatory). The weather signal on corridor scatterers is below the noise (about 3.5 mm).
  [West Sweden](reports/s1_baselines_west_sweden_2020-2025.md),
  [Malmbanan](reports/s1_baselines_north_malmbanan_2020-2025.md).
- **False alarms (H1).** At equal recall, weather baselines give no fewer false alarms
  than the sinusoid in either region. At recall 0.8 for a 10 mm/yr velocity change, the
  detectors raise about 80–100 false alarms per 100 track-km-yr in West Sweden and 10–15 at
  Kiruna. Their median delay is 7–12 months. [Report](reports/h1_detection_2020-2025.md).
- **Stenungsund (H5, descriptive).** An E6 segment next to the 2023 slide ranks in the top
  0.2% of 1,857 corridor segments by velocity anomaly from mid-2022. It is a steady
  −16 mm/yr LOS anomaly on one track, not an acceleration, and it continues after the failure.
  Scatterers on the failed ground are missing from this processing.
  [Report](reports/h5_stenungsund.md).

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
5. **Changing sampling.** Revisit went from 6 to 12 days after Sentinel-1B failed (Dec 2021).
6. **RMSE is fit, not accuracy.** EGMS RMSE is the residual against EGMS's own temporal model.

## Getting started

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m pytest
```

### EGMS access

1. Create a free account on the [Copernicus Land Monitoring Service](https://land.copernicus.eu)
   and generate a personal **CLMS API token** (a JSON service key).
2. Save it **outside this repository**, e.g. `%USERPROFILE%\.config\tjale\egms_token.json`, or
   point the `EGMS_TOKEN_FILE` environment variable at it. Never commit it.
3. Check access and see what a download would cost before fetching anything:

```powershell
.venv\Scripts\tjale egms list releases
.venv\Scripts\tjale egms search --region west_sweden --release 2019-2023
.venv\Scripts\tjale egms download --region west_sweden --release 2019-2023
.venv\Scripts\tjale egms ingest --release 2019-2023
.venv\Scripts\tjale network fetch --region west_sweden
.venv\Scripts\tjale segments --region west_sweden
.venv\Scripts\tjale meteo --region west_sweden
.venv\Scripts\tjale audit --region west_sweden --release 2019-2023
```

**Without an API token:** sign in to the [EGMS Explorer](https://egms.land.copernicus.eu)
with EU Login, download the Calibrated products by hand into
`data\raw\egms\<release>\L2B\` (keep the original file names), then run
`tjale egms ingest --release <release>` without `--region`. Track metadata is read from the
file name and the orbit direction from the LOS vector.

**Current data source (provisional).** Since early December 2026 the archive download fails
for signed-in users (the Explorer's session check loops). Until that is fixed, Tjäle reads
the **latest release only** (labelled 2020–2025) from the endpoints the public Explorer map
uses:

```powershell
.venv\Scripts\tjale explorer fetch --region west_sweden --buffer 50 --event-radius 1000
```

This indexes every Calibrated (L2B) point in the region from the map tiles (position, mean
velocity), then fetches attributes and full time series for points within 50 m of the
corridors and 1 km of the Stenungsund slide. The output has the same columns as the official
CSV files. These endpoints are undocumented and may change. Requests are spaced, run one at
a time and are cached. With only one release, the release-to-release analysis waits for the
archive. See `src/tjale/io/egms_explorer.py` for the format notes.

`tjale releases --before 2023-09-23` lists the releases an analyst could have used on a
given day.

## Data and attribution

- EGMS © European Union, Copernicus Land Monitoring Service. API usage follows the official
  [copernicus-land/egms-api](https://github.com/copernicus-land/egms-api) notebook. Data
  currently comes from the EGMS Explorer's map endpoints (see above), not the product files.
- Road and rail geometry © OpenStreetMap contributors, ODbL.
- Meteorological observations © SMHI (Swedish Meteorological and Hydrological Institute),
  open data. Stations are coastal or outside the region, so inland winters are likely
  underestimated; a gridded product (ERA5-Land) is planned.

## Licence

MIT (code). Data keep their own licences.
