"""Synthetic EGMS-like products for tests and dry runs. NOT real data.

The column layout mirrors what we expect in EGMS L2 CSVs (attributes, then one
``YYYYMMDD`` column per acquisition, values in mm). It must be checked against a real
file (``tjale.io.egms_ingest.describe_csv``) once downloads work; tests that depend on
the real schema should then use a trimmed real file instead.
"""

from __future__ import annotations

import zipfile
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

S1B_FAILURE = date(2021, 12, 23)


def sentinel1_dates(
    start: date, end: date, first: date | None = None, winter_months: frozenset[int] = frozenset()
) -> list[date]:
    """Acquisition dates for one relative orbit: 6-day repeat while Sentinel-1A and -1B
    both flew, 12-day after Sentinel-1B failed. Months in ``winter_months`` are dropped
    (a crude stand-in for snow-related removals)."""
    d = first or start
    out = []
    while d <= end:
        if d >= start and d.month not in winter_months:
            out.append(d)
        d += timedelta(days=6 if d < S1B_FAILURE else 12)
    return out


def fake_product(
    n_points: int,
    bbox: tuple[float, float, float, float],
    dates: list[date],
    seed: int = 0,
    subsidence_centre: tuple[float, float] | None = None,
) -> pl.DataFrame:
    """Wide EGMS-like table: linear trend + annual cycle + noise; optional subsidence bowl."""
    rng = np.random.default_rng(seed)
    min_lon, min_lat, max_lon, max_lat = bbox
    lon = rng.uniform(min_lon, max_lon, n_points)
    lat = rng.uniform(min_lat, max_lat, n_points)
    vel = rng.normal(0.0, 1.5, n_points)  # mm/yr
    if subsidence_centre is not None:
        d_km = np.hypot((lon - subsidence_centre[0]) * 58.0, (lat - subsidence_centre[1]) * 111.0)
        vel -= 12.0 * np.exp(-((d_km / 0.8) ** 2))
    amp = rng.gamma(2.0, 1.0, n_points)  # seasonal amplitude, mm
    t = np.array([(d - dates[0]).days / 365.25 for d in dates])
    doy = np.array([d.timetuple().tm_yday for d in dates]) / 365.25
    disp = vel[:, None] * t + amp[:, None] * np.sin(2 * np.pi * doy)[None, :]
    disp += rng.normal(0.0, 2.0, disp.shape)
    disp -= disp[:, :1]  # series start at zero, like a relative product
    attrs = pl.DataFrame(
        {
            "pid": [f"FAKE{seed:02d}{i:07d}" for i in range(n_points)],
            "mp_type": np.zeros(n_points, dtype=np.int64),
            "latitude": lat,
            "longitude": lon,
            "height": rng.uniform(0, 120, n_points),
            "rmse": np.abs(rng.normal(2.5, 0.7, n_points)),
            "temporal_coherence": rng.uniform(0.7, 1.0, n_points),
            "mean_velocity": vel,
            "acceleration": rng.normal(0, 0.2, n_points),
            "seasonality": amp,
        }
    )
    values = pl.DataFrame(
        {d.strftime("%Y%m%d"): disp[:, j].round(1) for j, d in enumerate(dates)}
    )
    return pl.concat([attrs, values], how="horizontal")


def write_fake_zip(wide: pl.DataFrame, path: Path, csv_name: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(csv_name, wide.write_csv())
    return path
