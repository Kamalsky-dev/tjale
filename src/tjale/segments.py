"""Chainage segments along transport corridors: the unit that screening ranks.

OSM maps a dual carriageway or a double-track railway as two parallel ways. Cutting both
into segments would double-count the corridor. So per corridor we pick **reference lines**:
merge the ways, then keep parts longest-first, dropping any part that mostly runs within
``dedup_m`` of a line already kept. Chainage is distance along a reference line; points are
assigned to the nearest reference line within a buffer and binned every ``length_m``.
"""

from __future__ import annotations

import math

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import LineString, MultiLineString
from shapely.ops import substring


def corridor_key(row: pd.Series) -> str:
    """Corridor name: road ref (E 6), rail name (Bohusbanan), else kind:class."""
    if row["kind"] == "road" and isinstance(row.get("ref"), str) and row["ref"]:
        return row["ref"].split(";")[0].strip()
    if isinstance(row.get("name"), str) and row["name"]:
        return row["name"]
    return f"{row['kind']}:{row['cls']}"


def _parts(geom) -> list[LineString]:
    if geom.is_empty:
        return []
    if isinstance(geom, LineString):
        return [geom]
    if isinstance(geom, MultiLineString):
        return list(geom.geoms)
    return [g for g in getattr(geom, "geoms", []) if isinstance(g, LineString)]


def reference_lines(
    network: gpd.GeoDataFrame, dedup_m: float = 60.0, min_length_m: float = 200.0
) -> gpd.GeoDataFrame:
    """One set of non-duplicated lines per corridor (metric CRS required)."""
    if network.crs is None or not network.crs.is_projected:
        raise ValueError("network must be in a projected (metric) CRS")
    net = network.assign(corridor=network.apply(corridor_key, axis=1))
    rows = []
    for (corridor, kind), part in net.groupby(["corridor", "kind"]):
        merged = shapely.line_merge(shapely.union_all(part.geometry.to_numpy()))
        candidates = sorted(_parts(merged), key=lambda g: g.length, reverse=True)
        kept: list[LineString] = []
        for cand in candidates:
            if cand.length < min_length_m:
                continue
            if kept:
                zone = shapely.union_all([k.buffer(dedup_m) for k in kept])
                if cand.intersection(zone).length / cand.length > 0.8:
                    continue  # the other carriageway / track of a line already kept
            kept.append(cand)
        for i, line in enumerate(kept):
            rows.append({"corridor": corridor, "kind": kind, "line_id": f"{corridor}#{i}",
                         "length_m": line.length, "geometry": line})
    columns = ["corridor", "kind", "line_id", "length_m", "geometry"]
    return gpd.GeoDataFrame(rows, columns=columns, geometry="geometry", crs=network.crs)


def cut_segments(lines: gpd.GeoDataFrame, length_m: float = 100.0) -> gpd.GeoDataFrame:
    """Cut each reference line into consecutive pieces of ``length_m`` (last one shorter)."""
    rows = []
    for rec in lines.itertuples(index=False):
        n = math.ceil(rec.geometry.length / length_m)
        for k in range(n):
            start, end = k * length_m, min((k + 1) * length_m, rec.geometry.length)
            rows.append({
                "corridor": rec.corridor, "kind": rec.kind, "line_id": rec.line_id,
                "seg_idx": k, "chainage_start_m": start, "chainage_end_m": end,
                "segment_id": f"{rec.line_id}/{k:05d}",
                "geometry": substring(rec.geometry, start, end),
            })
    columns = ["corridor", "kind", "line_id", "seg_idx", "chainage_start_m",
               "chainage_end_m", "segment_id", "geometry"]
    return gpd.GeoDataFrame(rows, columns=columns, geometry="geometry", crs=lines.crs)


def assign_points(
    points: gpd.GeoDataFrame,
    lines: gpd.GeoDataFrame,
    buffer_m: float = 50.0,
    length_m: float = 100.0,
) -> pd.DataFrame:
    """For each point within ``buffer_m`` of a reference line: line, chainage, segment.

    Returns one row per assigned point (index aligned with ``points``) with columns
    ``line_id, corridor, kind, dist_m, chainage_m, seg_idx, segment_id``.
    """
    if points.crs != lines.crs:
        raise ValueError("points and lines must share a CRS")
    joined = gpd.sjoin_nearest(
        points[["geometry"]], lines[["line_id", "corridor", "kind", "geometry"]],
        max_distance=buffer_m, distance_col="dist_m", how="inner",
    )
    joined = joined[~joined.index.duplicated(keep="first")]  # ties: keep one line
    line_geom = lines.set_index("line_id").geometry
    chainage = shapely.line_locate_point(
        line_geom.loc[joined["line_id"]].to_numpy(), joined.geometry.to_numpy()
    )
    seg_idx = np.floor(chainage / length_m).astype(int)
    out = pd.DataFrame({
        "line_id": joined["line_id"].to_numpy(),
        "corridor": joined["corridor"].to_numpy(),
        "kind": joined["kind"].to_numpy(),
        "dist_m": joined["dist_m"].to_numpy(),
        "chainage_m": chainage,
        "seg_idx": seg_idx,
    }, index=joined.index)
    out["segment_id"] = out["line_id"] + "/" + out["seg_idx"].map("{:05d}".format)
    return out
