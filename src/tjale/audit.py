"""Data audit: what does the EGMS sampling actually look like in a Swedish region?

Answers the Day-1 questions before any modelling:
* which dates were acquired per product (track/burst), and where the gaps are;
* whether gaps are winter gaps (snow) and how long they are;
* how the revisit interval changes (6 → 12 days after Sentinel-1B failed in Dec 2021);
* how many points fall along each kind of corridor, per km;
* how many points exist around an event such as the 2023 Stenungsund landslide.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date, timedelta

import geopandas as gpd
import numpy as np
import polars as pl
import shapely

WINTER_MONTHS = frozenset({12, 1, 2, 3})


def acquisition_calendar(series: pl.DataFrame) -> pl.DataFrame:
    """Per product and date: how many points have a value (a proxy for a valid acquisition)."""
    return (
        series.group_by(["product_id", "date"])
        .agg(pl.len().alias("n_points"))
        .sort(["product_id", "date"])
    )


def _winter_fraction(start: date, end: date) -> float:
    """Share of the days strictly between two acquisitions that fall in Dec–Mar."""
    days = (end - start).days - 1
    if days <= 0:
        return 0.0
    winter = sum(
        1 for k in range(1, days + 1) if (start + timedelta(days=k)).month in WINTER_MONTHS
    )
    return winter / days


def find_gaps(dates: Iterable[date], min_gap_days: int = 30) -> pl.DataFrame:
    """Intervals between consecutive acquisitions longer than ``min_gap_days``.

    ``winter_fraction`` is the share of the gap's days in Dec–Mar; a gap with more than half
    its days in winter is flagged ``is_winter``.
    """
    ds = sorted(set(dates))
    rows = []
    for a, b in zip(ds[:-1], ds[1:], strict=True):
        days = (b - a).days
        if days > min_gap_days:
            wf = _winter_fraction(a, b)
            rows.append(
                {
                    "last_before": a,
                    "first_after": b,
                    "days": days,
                    "winter_fraction": round(wf, 3),
                    "is_winter": wf > 0.5,
                }
            )
    schema = {
        "last_before": pl.Date,
        "first_after": pl.Date,
        "days": pl.Int64,
        "winter_fraction": pl.Float64,
        "is_winter": pl.Boolean,
    }
    return pl.DataFrame(rows, schema=schema)


def revisit_summary(dates: Iterable[date]) -> pl.DataFrame:
    """Per calendar year: number of acquisitions and the median / max interval in days."""
    ds = sorted(set(dates))
    if len(ds) < 2:
        return pl.DataFrame(
            schema={"year": pl.Int32, "n_acq": pl.UInt32, "median_days": pl.Float64,
                    "max_days": pl.Int64}
        )
    frame = pl.DataFrame({"date": ds}).with_columns(
        pl.col("date").diff().dt.total_days().alias("interval_days"),
        pl.col("date").dt.year().alias("year"),
    )
    return (
        frame.group_by("year")
        .agg(
            pl.len().alias("n_acq"),
            pl.col("interval_days").median().alias("median_days"),
            pl.col("interval_days").max().alias("max_days"),
        )
        .sort("year")
    )


def points_to_gdf(points: pl.DataFrame, crs: str = "EPSG:3006") -> gpd.GeoDataFrame:
    """EGMS point table (with ``lon``/``lat`` in WGS84) to a GeoDataFrame in ``crs``."""
    pdf = points.to_pandas()
    geom = gpd.points_from_xy(pdf["lon"], pdf["lat"], crs="EPSG:4326")
    return gpd.GeoDataFrame(pdf, geometry=geom, crs="EPSG:4326").to_crs(crs)


def in_bbox(points: pl.DataFrame, bbox: tuple[float, float, float, float]) -> pl.DataFrame:
    min_lon, min_lat, max_lon, max_lat = bbox
    return points.filter(
        pl.col("lon").is_between(min_lon, max_lon) & pl.col("lat").is_between(min_lat, max_lat)
    )


def corridor_density(
    points: gpd.GeoDataFrame, network: gpd.GeoDataFrame, buffer_m: float
) -> pl.DataFrame:
    """Points within ``buffer_m`` of each corridor kind, and points per km of mapped way.

    Way length is summed over OSM ways, so dual carriageways count twice; densities for
    motorways are therefore conservative (too low), not inflated.
    """
    if points.crs != network.crs:
        raise ValueError("points and network must share a CRS")
    x, y = points.geometry.x.to_numpy(), points.geometry.y.to_numpy()
    rows = []
    for kind, part in network.groupby("kind"):
        zone = shapely.union_all(part.geometry.buffer(buffer_m).to_numpy())
        shapely.prepare(zone)
        n_in = int(np.count_nonzero(shapely.contains_xy(zone, x, y)))
        km = float(part.geometry.length.sum()) / 1000.0
        rows.append(
            {
                "kind": kind,
                "buffer_m": buffer_m,
                "way_km": round(km, 1),
                "n_points": n_in,
                "points_per_km": round(n_in / km, 1) if km else None,
            }
        )
    return pl.DataFrame(rows)


def points_near(
    points: gpd.GeoDataFrame, lon: float, lat: float, radius_m: float
) -> gpd.GeoDataFrame:
    """Points within ``radius_m`` of a WGS84 location (points must be in a metric CRS)."""
    centre = gpd.GeoSeries(gpd.points_from_xy([lon], [lat]), crs="EPSG:4326").to_crs(points.crs)
    return points[points.geometry.distance(centre.iloc[0]) <= radius_m]
