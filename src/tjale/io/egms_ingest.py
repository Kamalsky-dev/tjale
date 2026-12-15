"""Turn downloaded EGMS L2 products into analysis tables.

An EGMS L2a/L2b CSV is "wide": one row per measurement point, attribute columns
(``pid``, coordinates, ``rmse``, ``mean_velocity`` ...) followed by one column per
acquisition date named ``YYYYMMDD`` holding LOS displacement in millimetres.

We write two Parquet tables per product:

* ``points``  – one row per point: attributes + product metadata (track, direction ...).
* ``series``  – long format ``(release, product_id, pid, date, disp_mm)``.

The long series table is what the audit, baselines and detectors read. Column names are
detected rather than hard-coded where possible, because the exact CSV schema should be
confirmed against real files (see ``describe_csv``).
"""

from __future__ import annotations

import re
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl

DATE_COL = re.compile(r"^\d{8}$")
LAT_CANDIDATES = ("latitude", "lat")
LON_CANDIDATES = ("longitude", "lon")
# Product metadata copied from the search hit onto every point.
HIT_FIELDS = (
    "productLevel",
    "productType",
    "release",
    "version",
    "burstId",
    "relativeOrbit",
    "burstCycle",
    "swath",
    "polarization",
    "direction",
    "direction_inferred",
)


@dataclass
class IngestResult:
    product_id: str
    n_points: int
    n_dates: int
    points_path: Path
    series_path: Path


# Expected product file name, e.g. EGMS_L2b_146_0377_IW2_VV_2019_2023_1.zip
# (pattern used by EGMS-toolkit; confirm against real downloads).
PRODUCT_NAME = re.compile(
    r"^EGMS_(?P<productLevel>L2[ab])_(?P<relativeOrbit>\d{1,3})_(?P<burstCycle>\d{4})_"
    r"(?P<swath>IW\d)_(?P<polarization>[VH]{2})_(?P<start>\d{4})_(?P<end>\d{4})_(?P<version>\d+)",
    re.IGNORECASE,
)


def hit_from_filename(name: str) -> dict[str, Any]:
    """Product metadata from a file name, for files downloaded by hand from the Explorer.

    Returns an empty dict when the name does not match the expected pattern. Direction
    (ascending/descending) is not in the name; see ``infer_direction``.
    """
    m = PRODUCT_NAME.match(Path(name).name)
    if not m:
        return {}
    g = m.groupdict()
    return {
        "filename": Path(name).name,
        "productLevel": g["productLevel"].upper(),
        "relativeOrbit": int(g["relativeOrbit"]),
        "burstCycle": g["burstCycle"],
        "swath": g["swath"].upper(),
        "polarization": g["polarization"].upper(),
        "release": f"{g['start']}-{g['end']}",
        "version": g["version"],
    }


def infer_direction(points: pl.DataFrame) -> str | None:
    """Orbit direction from the LOS unit vector, if the CSV provides ``los_east``.

    Assumes the EGMS convention that the LOS vector points from ground to satellite:
    an ascending (right-looking, northbound) satellite sits west of the target, so
    ``los_east`` < 0; descending sits east, so ``los_east`` > 0. Checked on one real point
    (2025 release, descending track D21-066 at Stenungsund: los_east = +0.617).
    """
    if "los_east" not in points.columns or points.height == 0:
        return None
    med = points.select(pl.col("los_east").median()).item()
    if med is None or med == 0:
        return None
    return "ascending" if med < 0 else "descending"


def date_columns(columns: list[str]) -> list[str]:
    return [c for c in columns if DATE_COL.match(c)]


def _pick(columns: list[str], candidates: tuple[str, ...]) -> str | None:
    lowered = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand in lowered:
            return lowered[cand]
    return None


def read_wide_csv(path: str | Path) -> pl.DataFrame:
    """Read an EGMS CSV. Date columns are forced to float (mm); ``pid`` stays a string."""
    header = pl.read_csv(path, n_rows=0).columns
    overrides: dict[str, Any] = {c: pl.Float64 for c in date_columns(header)}
    if "pid" in header:
        overrides["pid"] = pl.Utf8
    return pl.read_csv(path, schema_overrides=overrides, infer_schema_length=10_000)


def split_wide(
    wide: pl.DataFrame, release: str, product_id: str, hit: dict[str, Any] | None = None
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Split a wide EGMS table into (points, long series)."""
    cols = wide.columns
    dcols = date_columns(cols)
    if not dcols:
        raise ValueError(f"{product_id}: no YYYYMMDD displacement columns found")
    if "pid" not in cols:
        raise ValueError(f"{product_id}: no 'pid' column found")
    lat, lon = _pick(cols, LAT_CANDIDATES), _pick(cols, LON_CANDIDATES)
    if lat is None or lon is None:
        raise ValueError(f"{product_id}: no latitude/longitude columns found in {cols[:12]}...")

    meta = {"release": release, "product_id": product_id}
    for key in HIT_FIELDS:
        if hit and hit.get(key) is not None:
            meta[f"egms_{key}"] = hit[key]

    attr_cols = [c for c in cols if c not in dcols]
    points = (
        wide.with_columns(
            pl.sum_horizontal(pl.col(dcols).is_not_null().cast(pl.Int32)).alias("n_obs")
        )
        .select([*attr_cols, "n_obs"])
        .rename({lat: "lat", lon: "lon"})
        .with_columns([pl.lit(v).alias(k) for k, v in meta.items()])
    )
    series = (
        wide.select(["pid", *dcols])
        .unpivot(index="pid", on=dcols, variable_name="date", value_name="disp_mm")
        .drop_nulls("disp_mm")
        .with_columns(
            pl.col("date").str.strptime(pl.Date, "%Y%m%d"),
            pl.lit(release).alias("release"),
            pl.lit(product_id).alias("product_id"),
        )
        .select(["release", "product_id", "pid", "date", "disp_mm"])
        .sort(["pid", "date"])
    )
    return points, series


def ingest_product(
    archive: str | Path,
    out_dir: str | Path,
    release: str,
    hit: dict[str, Any] | None = None,
) -> list[IngestResult]:
    """Ingest one downloaded product (a .zip with CSV member(s), or a bare .csv)."""
    archive, out_dir = Path(archive), Path(out_dir)
    (out_dir / "points").mkdir(parents=True, exist_ok=True)
    (out_dir / "series").mkdir(parents=True, exist_ok=True)

    results: list[IngestResult] = []
    with tempfile.TemporaryDirectory() as tmp:
        if archive.suffix.lower() == ".zip":
            with zipfile.ZipFile(archive) as zf:
                members = [m for m in zf.namelist() if m.lower().endswith(".csv")]
                if not members:
                    raise ValueError(f"{archive.name}: no CSV inside")
                csv_paths = [Path(zf.extract(m, tmp)) for m in members]
        else:
            csv_paths = [archive]

        meta = dict(hit) if hit else hit_from_filename(archive.name)
        for csv_path in csv_paths:
            product_id = csv_path.stem
            wide = read_wide_csv(csv_path)
            if "direction" not in meta and (direction := infer_direction(wide)):
                meta["direction"] = direction
                meta["direction_inferred"] = True
            points, series = split_wide(wide, release, product_id, meta)
            p_path = out_dir / "points" / f"{product_id}.parquet"
            s_path = out_dir / "series" / f"{product_id}.parquet"
            points.write_parquet(p_path)
            series.write_parquet(s_path)
            results.append(
                IngestResult(
                    product_id=product_id,
                    n_points=points.height,
                    n_dates=series.select(pl.col("date").n_unique()).item(),
                    points_path=p_path,
                    series_path=s_path,
                )
            )
    return results


def describe_csv(path: str | Path, n_rows: int = 5) -> dict[str, Any]:
    """Quick schema look at a real EGMS CSV: attribute columns and date range."""
    head = pl.read_csv(path, n_rows=n_rows)
    dcols = date_columns(head.columns)
    return {
        "attribute_columns": [c for c in head.columns if c not in dcols],
        "n_date_columns": len(dcols),
        "first_date": dcols[0] if dcols else None,
        "last_date": dcols[-1] if dcols else None,
    }
