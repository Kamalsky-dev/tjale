"""H1 and the detector comparison (PREREGISTRATION.md, amendment A4)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import geopandas as gpd
import numpy as np
import polars as pl
from pyproj import Transformer

from tjale import config
from tjale import detect as dt
from tjale.baselines import residuals, to_matrix, weather_covariates
from tjale.s1 import EXCLUSIONS
from tjale.segments import assign_points

GRID_NOTE = (
    '- Implementation note: the first run used CUSUM threshold grids ending at h = '
    '30, where recall was still above 0.8, so the A4 operating point lay beyond the '
    'grid. The grids were widened (D2/D4 up to h = 1000, D1 up to 15) and the run '
    'repeated; the A4 rule is unchanged.'
)

LIMITATIONS = """## Stated limitations

- **Look-ahead in the stable-point filter.** "Presumed stable" (A4) uses EGMS
  `mean_velocity` and `acceleration`. EGMS computes both over the whole release
  (2021-2025), including the 2024-25 monitoring window that is scored here. Segments that
  drift during monitoring are therefore more likely to be dropped, so these false-alarm
  rates are probably a lower bound for the real network. The filter was pre-registered and
  is not changed here; amendment A6 adds a sensitivity check that selects stable points
  from pre-2024 data only.
- **"False" alarms are not all false.** A ±2 mm/yr filter cannot exclude real slow motion,
  so some alarms on clean series may be real ground motion. Cross-track agreement (H3′, A6)
  tests this.
- **Synthetic changes only.** Recall and delay come from injected linear velocity changes
  on one track; real precursors may have other shapes.
"""


def build_segtracks(region: str, release: str = "2020-2025", level: str = "L2B"
                    ) -> tuple[list[dt.SegTrack], dict[str, int]]:
    base = config.data_dir() / "interim" / "egms" / release / level
    min_lon, min_lat, max_lon, max_lat = config.region(region).bbox
    points = pl.read_parquet(base / "points" / "*.parquet").filter(
        pl.col("lon").is_between(min_lon, max_lon) & pl.col("lat").is_between(min_lat, max_lat)
    )
    to_m = Transformer.from_crs("EPSG:4326", config.metric_crs(), always_xy=True)
    x, y = to_m.transform(points["lon"].to_numpy(), points["lat"].to_numpy())
    points = points.with_columns(pl.Series("x", x), pl.Series("y", y))
    excl = None
    if region in EXCLUSIONS:
        lon0, lat0, r, _ = EXCLUSIONS[region]
        excl = (*to_m.transform(lon0, lat0), r)
    stable = dt.presumed_stable(points, excl)

    lines = gpd.read_parquet(config.data_dir() / "interim" / "segments" / f"{region}_lines.parquet")
    gdf = gpd.GeoDataFrame(geometry=gpd.points_from_xy(stable["x"], stable["y"]),
                           crs=config.metric_crs())
    asg = assign_points(gdf.to_crs(lines.crs), lines, buffer_m=50.0, length_m=100.0)
    seg_col = np.full(stable.height, None, dtype=object)
    seg_col[asg.index.to_numpy()] = asg["segment_id"].to_numpy()
    stable = stable.with_columns(pl.Series("segment_id", seg_col.tolist(), dtype=pl.Utf8)).filter(
        pl.col("segment_id").is_not_null()
    )

    meteo = config.data_dir() / "interim" / "meteo"
    cov = weather_covariates(pl.read_parquet(meteo / f"{region}_daily.parquet"),
                             pl.read_parquet(meteo / f"{region}_degree_days.parquet"))
    series = pl.scan_parquet(base / "series" / "*.parquet").filter(
        pl.col("product_id").is_in(stable["product_id"].unique().to_list())
    ).collect()

    tracks = []
    for product_id in sorted(stable["product_id"].unique().to_list()):
        sp = stable.filter(pl.col("product_id") == product_id)
        pm = to_matrix(series, product_id, sp["pid"].to_list())
        attrs = pl.DataFrame({"pid": pm.pids}).join(sp.select("pid", "segment_id", "x", "y"),
                                                    on="pid", how="left")
        groups = dt.group_rows(attrs["segment_id"].to_numpy())
        keys = sorted(groups)
        if not keys:
            continue
        xs, ys = attrs["x"].to_numpy(), attrs["y"].to_numpy()
        st = dt.SegTrack(
            product_id=product_id, keys=keys,
            x=np.array([xs[groups[k]].mean() for k in keys]),
            y=np.array([ys[groups[k]].mean() for k in keys]),
            dates=pm.dates,
            t0_idx=dt.draw_t0(pm.dates, len(keys), np.random.default_rng(0)),
        )
        for model in dt.MODELS:
            st.R[model] = dt.median_series(residuals(pm, cov, model, dt.SPLIT), groups, keys)
        tracks.append(st)
        print(f"  {product_id}: {len(sp)} stable points -> {len(keys)} segment-tracks", flush=True)
    info = {"points": points.height, "stable": stable.height,
            "segment_tracks": sum(len(t.keys) for t in tracks)}
    return tracks, info


def pool(tracks: list[dt.SegTrack], model: str, detector: str) -> dt.Pooled:
    keys, blocks, exp, alarms, delay = [], [], [], [], []
    det = {dv: [] for dv in dt.DV}
    for st in tracks:
        sc = dt.scores(st, model, detector)
        if sc is None:
            continue
        v = sc["valid"]
        keys += [f"{st.product_id}|{st.keys[i]}" for i in v]
        blocks += [f"{int(st.x[i] // dt.BLOCK_M)}_{int(st.y[i] // dt.BLOCK_M)}" for i in v]
        exp.append(np.full(len(v), dt.SEG_KM * st.monitoring_years))
        alarms.append(sc["alarms"])
        delay.append(sc["delay_days"])
        for dv in dt.DV:
            det[dv].append(sc[f"first_{dv:g}"] >= 0)
    return dt.Pooled(np.array(keys), np.array(blocks), np.concatenate(exp),
                     np.concatenate(alarms), {dv: np.concatenate(det[dv]) for dv in dt.DV},
                     np.concatenate(delay))


def subset(p: dt.Pooled, keys: np.ndarray) -> dt.Pooled:
    pos = {k: i for i, k in enumerate(p.keys)}
    idx = np.array([pos[k] for k in keys])
    return dt.Pooled(p.keys[idx], p.block[idx], p.exposure_km_yr[idx], p.alarms[idx],
                     {dv: v[idx] for dv, v in p.detected.items()}, p.delay[idx])


def compare(a: dt.Pooled, b: dt.Pooled, detector: str) -> dict:
    keys = np.array(sorted(set(a.keys) & set(b.keys)))
    a, b = subset(a, keys), subset(b, keys)
    max_a = a.detected[dt.DV_PRIMARY].mean(axis=0).max()
    max_b = b.detected[dt.DV_PRIMARY].mean(axis=0).max()
    target = min(dt.RECALL, max_a, max_b)
    oa = dt.operating_point(a, dt.H_GRID[detector], target)
    ob = dt.operating_point(b, dt.H_GRID[detector], target)
    boot = dt.paired_bootstrap(a, b, target)
    return {"target_recall": target, "fa_a": oa["fa_100km_yr"], "fa_b": ob["fa_100km_yr"],
            "estimate": oa["fa_100km_yr"] - ob["fa_100km_yr"], **boot, "n_series": len(keys)}


def md_table(df: pl.DataFrame) -> str:
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    for r in df.iter_rows():
        lines.append("| " + " | ".join(f"{v:.3g}" if isinstance(v, float) else str(v)
                                       for v in r) + " |")
    return "\n".join(lines)


def run(regions: list[str], release: str = "2020-2025", level: str = "L2B") -> Path:
    sections, h1_rows = [], []
    for region in regions:
        print(f"{region}: building segment-track series", flush=True)
        tracks, info = build_segtracks(region, release, level)
        pooled = {}
        rows = []
        for model in dt.MODELS:
            for det in dt.DETECTORS:
                p = pool(tracks, model, det)
                pooled[(model, det)] = p
                op = dt.operating_point(p, dt.H_GRID[det], dt.RECALL)
                rows.append({"baseline": model, "detector": det, **op})
                print(f"  {model} {det}: FA {op['fa_100km_yr']:.3g}/100 km-yr at h={op['h']}",
                      flush=True)
        table = pl.DataFrame(rows)
        h1 = compare(pooled[("B1", "D2")], pooled[("B2p", "D2")], "D2")
        h1_rows.append({"region": region, **h1})
        b2 = compare(pooled[("B1", "D2")], pooled[("B2", "D2")], "D2")
        d4 = compare(pooled[("B1", "D2")], pooled[("B1", "D4")], "D2")
        extra = pl.DataFrame([
            {"comparison": "FA(B1) − FA(B2), D2 (descriptive)", **b2},
            {"comparison": "FA(D2) − FA(D4), B1 (descriptive; D2 thresholds grid)", **d4},
        ])
        sections.append(
            f"## {region}\n\n"
            f"- Corridor points in region: {info['points']:,}; presumed stable: "
            f"{info['stable']:,}; qualifying segment-tracks: {info['segment_tracks']:,}.\n\n"
            f"### Operating points (recall {dt.RECALL} at Δv = {dt.DV_PRIMARY:g} mm/yr)\n\n"
            f"{md_table(table)}\n\n"
            f"### Other paired comparisons\n\n{md_table(extra)}\n"
        )
    verdict = dt.h1_verdict(h1_rows)
    out = config.repo_root() / "reports" / f"h1_detection_{release}.md"
    out.write_text(
        f"# H1 and detector benchmark — EGMS {level} {release}\n\n"
        f"Generated {datetime.now():%Y-%m-%d %H:%M}. Design fixed in PREREGISTRATION.md "
        f"amendment A4 (committed before any detector was run).\n\n"
        f"- Baselines fitted per point before {dt.SPLIT}; monitoring from then on.\n"
        f"- Injection: LOS velocity change Δv from a random t0; recall = alarm at or after "
        f"t0. False alarms counted on the uninjected series, per 100 km-yr "
        f"(km of segment × track).\n"
        f"- 95% CI: 2,000 paired resamples of 5 km blocks, thresholds recalibrated in each.\n"
        f"{GRID_NOTE}\n\n"
        f"## H1: FA(B1) − FA(B2′), detector D2\n\n**Verdict (A4 rule): {verdict}**\n\n"
        f"{md_table(pl.DataFrame(h1_rows))}\n\n"
        f"Positive differences mean B2′ (weather anomalies) has fewer false alarms.\n\n"
        + "\n".join(sections) + "\n" + LIMITATIONS,
        encoding="utf-8",
    )
    return out
