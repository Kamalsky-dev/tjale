"""S1 / S1′ (PREREGISTRATION.md): held-out 2025 fit of baselines on corridor points.

B2′ (code name B2p) was defined in amendment A2 after S1 had been seen on West Sweden, so
there its comparison is exploratory; in any other region it is the confirmatory S1′ test.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import geopandas as gpd
import polars as pl

from tjale import config
from tjale.baselines import block_bootstrap_mean, decide, s1_scores, to_matrix, weather_covariates

COHERENCE = (0.5, 0.6, 0.7)  # 0.6 is the pre-registered setting
BLOCKS_M = (2500, 5000, 10000)  # 5000 is the pre-registered setting
CORRIDOR_M = 50.0
B2P_SEEN_REGIONS = {"west_sweden"}  # regions whose S1 result motivated B2′ (A2)
# A3: descriptive sensitivity excluding mining subsidence (lon, lat, radius m, label).
EXCLUSIONS = {"north_malmbanan": (20.185, 67.835, 3000.0, "Kirunavaara mine")}


def _population(points: pl.DataFrame, region: str) -> pl.DataFrame:
    """Add corridor kind (nearest way within 50 m), SWEREF99 TM coordinates and block ids."""
    crs = config.metric_crs()
    gdf = gpd.GeoDataFrame(
        points.select("pid", "product_id").to_pandas(),
        geometry=gpd.points_from_xy(points["lon"].to_numpy(), points["lat"].to_numpy()),
        crs="EPSG:4326",
    ).to_crs(crs)
    net = gpd.read_parquet(config.data_dir() / "raw" / "network" / f"osm_{region}.parquet")
    near = gpd.sjoin_nearest(gdf, net.to_crs(crs)[["kind", "geometry"]], how="left",
                             max_distance=CORRIDOR_M, distance_col="dist_m")
    near = near[~near.index.duplicated(keep="first")]
    x, y = gdf.geometry.x.to_numpy(), gdf.geometry.y.to_numpy()
    extra = {
        "kind": [k if isinstance(k, str) else None for k in near["kind"].tolist()],
        "x": x,
        "y": y,

        **{f"block_{b}": [f"{int(xi // b)}_{int(yi // b)}" for xi, yi in zip(x, y, strict=True)]
           for b in BLOCKS_M},
    }
    return points.with_columns([pl.Series(k, v) for k, v in extra.items()])


def run(region: str, release: str = "2020-2025", level: str = "L2B") -> Path:
    base = config.data_dir() / "interim" / "egms" / release / level
    min_lon, min_lat, max_lon, max_lat = config.region(region).bbox
    points = pl.read_parquet(base / "points" / "*.parquet").filter(
        pl.col("lon").is_between(min_lon, max_lon) & pl.col("lat").is_between(min_lat, max_lat)
    )
    series = pl.scan_parquet(base / "series" / "*.parquet").filter(
        pl.col("product_id").is_in(points["product_id"].unique().to_list())
    ).collect()
    meteo = config.data_dir() / "interim" / "meteo"
    cov = weather_covariates(
        pl.read_parquet(meteo / f"{region}_daily.parquet"),
        pl.read_parquet(meteo / f"{region}_degree_days.parquet"),
    )

    pop = _population(points.filter(pl.col("temporal_coherence") >= min(COHERENCE)), region)
    pop = pop.filter(pl.col("kind").is_not_null())  # within 50 m of the network

    scores = []
    for product_id in pop["product_id"].unique().sort().to_list():
        pids = pop.filter(pl.col("product_id") == product_id)["pid"].to_list()
        pm = to_matrix(series, product_id, pids)
        scores.append(s1_scores(pm, cov))
        print(f"{product_id}: {len(pids)} points scored", flush=True)
    sc = pl.concat(scores).join(
        pop.select("pid", "product_id", "kind", "temporal_coherence", "egms_direction", "x", "y",
                   *[f"block_{b}" for b in BLOCKS_M]),
        on=["pid", "product_id"],
    ).with_columns(
        (pl.col("mae_B1") - pl.col("mae_B2")).alias("d_B1_B2"),
        (pl.col("mae_B0") - pl.col("mae_B1")).alias("d_B0_B1"),
        (pl.col("mae_B1") - pl.col("mae_B2p")).alias("d_B1_B2p"),
    )
    out_dir = config.repo_root() / "reports"
    out_dir.mkdir(exist_ok=True)
    sc_path = config.data_dir() / "processed" / f"s1_scores_{region}_{release}.parquet"
    sc_path.parent.mkdir(parents=True, exist_ok=True)
    sc.write_parquet(sc_path)

    def row(frame: pl.DataFrame, col: str, block: int, label: str) -> dict:
        res = block_bootstrap_mean(frame[col].to_numpy(), frame[f"block_{block}"].to_numpy())
        return {"comparison": col.replace("d_", "").replace("_", " − "), "subset": label,
                **{k: round(v, 3) if isinstance(v, float) else v for k, v in res.items()},
                "verdict": decide(res)}

    primary = sc.filter(pl.col("temporal_coherence") >= 0.6)
    confirm_b2p = region not in B2P_SEEN_REGIONS
    rows = [row(primary, "d_B1_B2", 5000, "primary"), row(primary, "d_B0_B1", 5000, "primary")]
    if confirm_b2p:
        rows.insert(0, row(primary, "d_B1_B2p", 5000, "primary (S1′)"))
        if region in EXCLUSIONS:
            from pyproj import Transformer

            lon0, lat0, radius, what = EXCLUSIONS[region]
            x0, y0 = Transformer.from_crs("EPSG:4326", config.metric_crs(),
                                          always_xy=True).transform(lon0, lat0)
            far = primary.filter(((pl.col("x") - x0) ** 2 + (pl.col("y") - y0) ** 2)
                                 > radius**2)
            r = row(far, "d_B1_B2p", 5000, f"S1′ without {radius / 1000:g} km around {what} (A3)")
            r["verdict"] = "descriptive: " + r["verdict"]
            rows.insert(1, r)
    for coh in (0.5, 0.7):
        rows.append(row(sc.filter(pl.col("temporal_coherence") >= coh), "d_B1_B2", 5000,
                        f"coherence ≥ {coh}"))
    for b in (2500, 10000):
        rows.append(row(primary, "d_B1_B2", b, f"blocks {b / 1000:g} km"))
    for kind in ("road", "rail"):
        rows.append(row(primary.filter(pl.col("kind") == kind), "d_B1_B2", 5000, f"{kind} only"))
    for direction in ("ascending", "descending"):
        rows.append(row(primary.filter(pl.col("egms_direction") == direction), "d_B1_B2", 5000,
                        f"{direction} only"))
    table = pl.DataFrame(rows)

    med = primary.select(
        *[pl.col(f"mae_{m}").median().round(2).alias(f"median MAE {m} (mm)") for m in
          ("B0", "B1", "B2", "B2p")],
        *[pl.col(f"train_rmse_{m}").median().round(2).alias(f"median train RMSE {m} (mm)")
          for m in ("B0", "B1", "B2", "B2p")],
        (pl.col("d_B1_B2") > 0).mean().round(3).alias("share B2 beats B1"),
        (pl.col("d_B1_B2p") > 0).mean().round(3).alias("share B2p beats B1"),
    )

    # Exploratory (added after seeing the primary result): split by EGMS's own seasonal
    # amplitude, to see whether the weather model matters where seasonality exists.
    seas = primary.join(points.select("pid", "product_id", "seasonality", "rmse_ts"),
                        on=["pid", "product_id"])
    q90, q99 = seas["seasonality"].quantile(0.9), seas["seasonality"].quantile(0.99)
    explo = []
    amp = pl.col("seasonality")
    for label, sub in (("seasonality < p90", seas.filter(amp < q90)),
                       (f"seasonality ≥ p90 ({q90:.1f} mm)", seas.filter(amp >= q90)),
                       (f"seasonality ≥ p99 ({q99:.1f} mm)", seas.filter(amp >= q99))):
        for col in ("d_B0_B1", "d_B1_B2", "d_B1_B2p"):
            r = row(sub, col, 5000, label)
            r.pop("verdict")
            explo.append(r)
    if not confirm_b2p:
        r = row(primary, "d_B1_B2p", 5000, "all (B2′ motivated by this data)")
        r.pop("verdict")
        explo.insert(0, r)
        for label, sub in (*((f"{k} only", primary.filter(pl.col("kind") == k))
                             for k in ("road", "rail")),
                           *((f"{d} only", primary.filter(pl.col("egms_direction") == d))
                             for d in ("ascending", "descending"))):
            r = row(sub, "d_B1_B2p", 5000, label)
            r.pop("verdict")
            explo.append(r)
    explo_table = pl.DataFrame(explo)
    noise = (f"Median EGMS `rmse_ts` {seas['rmse_ts'].median():.2f} mm; median EGMS "
             f"seasonal amplitude {seas['seasonality'].median():.2f} mm.")

    def md_table(df: pl.DataFrame) -> str:
        cols = df.columns
        lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.iter_rows()]
        return "\n".join(lines)

    months = ", ".join(str(mo) for mo in series["date"].dt.month().unique().sort().to_list())
    report = out_dir / f"s1_baselines_{region}_{release}.md"
    report.write_text(
        f"# S1: held-out 2025 fit of seasonal baselines — {region}, EGMS {level} {release}\n\n"
        f"Generated {datetime.now():%Y-%m-%d %H:%M}. Pre-registered in PREREGISTRATION.md "
        f"(S1, amendments A1–A3); hashes in reports/prereg_hash.txt. B2p = B2′ "
        f"(sinusoid + weather anomalies, A2)"
        f"{'; B1 − B2p is the confirmatory S1′ test here' if confirm_b2p else ''}.\n\n"
        f"- Train: acquisitions before 2025-01-01; test: 2025. Months with acquisitions: "
        f"{months}.\n"
        f"- Population: points within {CORRIDOR_M:.0f} m of the corridor network, "
        f"temporal coherence ≥ 0.6: **{primary.height:,}** points "
        f"({primary['product_id'].n_unique()} products).\n"
        f"- Difference = MAE(first) − MAE(second); positive means the second model is better.\n"
        f"- 95% CI: 2,000 bootstrap resamples of spatial blocks; differences under 0.1 mm "
        f"are called negligible.\n\n"
        f"## Results\n\n{md_table(table)}\n\n## Medians (primary population)\n\n"
        f"{md_table(med)}\n\n{noise}\n\n"
        f"## Exploratory (not pre-registered)\n\n"
        f"Splits by EGMS's own seasonal-amplitude attribute were chosen after seeing the "
        f"result above"
        f"{'' if confirm_b2p else ', and B2′ was defined after seeing it (A2)'}. "
        f"No verdicts: this generates hypotheses, it does not test them.\n\n"
        f"{md_table(explo_table)}\n",
        encoding="utf-8",
    )
    return report
