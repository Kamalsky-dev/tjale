"""SMHI open meteorological observations (opendata-download-metobs.smhi.se).

Parameters used:
  2 = air temperature, daily mean (degC)
  5 = precipitation, daily sum (mm), measured 06 UTC
  8 = snow depth, once a day at 06 UTC (m)

Data: © SMHI, open data. Check SMHI's current licence terms before redistributing.
"""

from __future__ import annotations

import math
from datetime import UTC, date, datetime, timedelta

import polars as pl
import requests

API = "https://opendata-download-metobs.smhi.se/api/version/1.0"
USER_AGENT = "tjale-research/0.1 (SMHI open data client)"
PARAMS = {2: "t_mean_c", 5: "precip_mm", 8: "snow_depth_m"}


def _ms_to_date(ms: int) -> date:
    return (datetime(1970, 1, 1, tzinfo=UTC) + timedelta(milliseconds=ms)).date()


def _get(url: str) -> requests.Response:
    resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=120)
    resp.raise_for_status()
    return resp


def stations(param: int) -> pl.DataFrame:
    raw = _get(f"{API}/parameter/{param}.json").json()["station"]
    return pl.DataFrame(
        [
            {
                "param": param,
                "station_id": int(s["key"]),
                "name": s["name"],
                "lon": float(s["longitude"]),
                "lat": float(s["latitude"]),
                "active": bool(s["active"]),
                "from_date": _ms_to_date(s["from"]),
                "to_date": _ms_to_date(s["to"]),
            }
            for s in raw
        ]
    )


def nearest_stations(
    table: pl.DataFrame, lon: float, lat: float, k: int, cover_from: date, cover_to: date
) -> pl.DataFrame:
    """The ``k`` nearest stations whose record spans ``cover_from``..``cover_to``."""
    km_per_deg_lon = 111.2 * math.cos(math.radians(lat))
    return (
        table.filter((pl.col("from_date") <= cover_from) & (pl.col("to_date") >= cover_to))
        .with_columns(
            (
                (((pl.col("lon") - lon) * km_per_deg_lon) ** 2
                 + ((pl.col("lat") - lat) * 111.2) ** 2).sqrt()
            ).alias("dist_km")
        )
        .sort("dist_km")
        .head(k)
    )


def parse_csv(text: str, param: int) -> pl.DataFrame:
    """Parse an SMHI data.csv: metadata block, then a header row containing 'Kvalitet'.

    Daily means use 'Representativt dygn' as the date; momentary values use 'Datum'.
    The value is the column just before 'Kvalitet'.
    """
    lines = text.lstrip("﻿").splitlines()
    head_idx = next(i for i, ln in enumerate(lines) if "Kvalitet" in ln.split(";"))
    header = lines[head_idx].split(";")
    date_col = header.index("Representativt dygn") if "Representativt dygn" in header else (
        header.index("Datum")
    )
    q_col = header.index("Kvalitet")
    val_col = q_col - 1
    rows = []
    for ln in lines[head_idx + 1 :]:
        parts = ln.split(";")
        if len(parts) <= q_col or not parts[date_col]:
            continue
        rows.append((parts[date_col], parts[val_col], parts[q_col]))
    frame = pl.DataFrame(rows, schema=["date", "value", "quality"], orient="row")
    return frame.with_columns(
        pl.col("date").str.strptime(pl.Date, "%Y-%m-%d"),
        pl.col("value").cast(pl.Float64, strict=False),
        pl.lit(PARAMS.get(param, f"param_{param}")).alias("variable"),
    ).select(["variable", "date", "value", "quality"])


def station_series(param: int, station_id: int, period: str = "corrected-archive") -> pl.DataFrame:
    """Quality-controlled archive (everything except the latest ~3 months)."""
    text = _get(f"{API}/parameter/{param}/station/{station_id}/period/{period}/data.csv").content
    frame = parse_csv(text.decode("utf-8"), param)
    return frame.with_columns(pl.lit(station_id).alias("station_id"))
