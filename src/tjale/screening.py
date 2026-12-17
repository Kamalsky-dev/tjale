"""The screening layer: one row per 100 m corridor segment, ranked by velocity anomaly.

This is the product an engineer would load: where along the network the ground moves
differently from its surroundings, how strongly, and whether a second track of the same
orbit direction sees the same thing.

* ``s_v``: the A5 velocity anomaly on the whole release. Per track: the median B1 velocity
  of the segment's points minus the median over that track's segment-tracks in the same
  5 km block (mm/yr, line of sight). Per segment: the track with the largest |anomaly|.
* ``pct``: percentile rank of |s_v| in the region (100 = most anomalous).
* ``n_tracks``: tracks with at least 3 points (coherence ≥ 0.6) on the segment.
* ``confirmed``: at least two tracks of one orbit direction put the segment in their
  top 5% with the same sign (the H3′ secondary alert, amendment A6).

Output: GeoParquet (EPSG:3006) for analysis and the API; GeoJSON (WGS84) for the map.
The geometry derives from OpenStreetMap (ODbL), the values from Copernicus EGMS.
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pandas as pd
import polars as pl

from tjale import config, h3


def build(region: str, release: str = "2020-2025", level: str = "L2B") -> gpd.GeoDataFrame:
    geo = gpd.read_parquet(config.data_dir() / "interim" / "segments" / f"{region}_seg100.parquet")
    out = layer(h3.sv_alert_table(region, release, level), geo)
    out.insert(0, "region", region)
    out["release"] = release
    return out


def layer(tab: h3.AlertTable, geo: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Segment rows from per-track S_v alerts (``h3.sv_alert_table``) and segment geometry."""
    st = pl.DataFrame({
        "product_id": tab.product, "segment_id": tab.segment, "direction": tab.direction,
        "s_v_track": tab.value, "alert": tab.alert, "sign": tab.sign,
    })
    best = (
        st.sort(pl.col("s_v_track").abs(), descending=True)
        .group_by("segment_id", maintain_order=True)
        .agg(pl.col("s_v_track").first().alias("s_v"),
             pl.col("product_id").first().str.replace("explorer_", "").str.split("-L2B")
             .list.first().alias("best_track"),
             pl.len().alias("n_tracks"))
    )
    conf = (
        st.filter(pl.col("alert"))
        .group_by(["segment_id", "direction", "sign"])
        .agg(pl.len().alias("n"))
        .filter(pl.col("n") >= 2)
        .select("segment_id").unique()
        .with_columns(pl.lit(True).alias("confirmed"))
    )
    seg = best.join(conf, on="segment_id", how="left").with_columns(
        pl.col("confirmed").fill_null(False),
        (100.0 * pl.col("s_v").abs().rank("max") / pl.col("s_v").count()).alias("pct"),
    )
    out = geo[["segment_id", "corridor", "kind", "chainage_start_m", "geometry"]].merge(
        seg.to_pandas(), on="segment_id", how="inner")
    return out.sort_values("pct", ascending=False).reset_index(drop=True)


def export(region: str, release: str = "2020-2025", level: str = "L2B") -> dict[str, Path]:
    gdf = build(region, release, level)
    proc = config.data_dir() / "processed"
    proc.mkdir(parents=True, exist_ok=True)
    pq = proc / f"screening_{region}_{release}.parquet"
    gdf.to_parquet(pq)
    web = gdf.to_crs("EPSG:4326").copy()
    web["geometry"] = web.geometry.simplify(1e-5)
    for col in ("s_v", "pct"):
        web[col] = web[col].round(2)
    js = config.repo_root() / "docs" / "map" / f"screening_{region}.geojson"
    js.parent.mkdir(parents=True, exist_ok=True)
    web.to_file(js, driver="GeoJSON", COORDINATE_PRECISION=6)
    return {"parquet": pq, "geojson": js, "n": len(gdf),
            "confirmed": int(gdf["confirmed"].sum()),
            "top": gdf.head(5)[["segment_id", "s_v", "n_tracks", "confirmed"]]}


def load_all(release: str = "2020-2025") -> gpd.GeoDataFrame:
    """Every exported region, for the API."""
    files = sorted((config.data_dir() / "processed").glob(f"screening_*_{release}.parquet"))
    if not files:
        raise FileNotFoundError("no screening layer; run `tjale export --region ...` first")
    gdf = gpd.GeoDataFrame(pd.concat([gpd.read_parquet(f) for f in files], ignore_index=True),
                           crs="EPSG:3006")
    gdf["s_v"] = gdf["s_v"].astype(float)
    return gdf


def bbox_filter(gdf: gpd.GeoDataFrame, bbox: tuple[float, float, float, float]
                ) -> gpd.GeoDataFrame:
    """Rows intersecting a WGS84 bbox (min_lon, min_lat, max_lon, max_lat)."""
    from shapely.geometry import box

    area = gpd.GeoSeries([box(*bbox)], crs="EPSG:4326").to_crs(gdf.crs).iloc[0]
    return gdf[gdf.intersects(area)]

