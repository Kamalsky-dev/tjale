"""A minimal read-only API over the screening layer.

    uvicorn tjale.api:app            # or: tjale serve

Endpoints:
* ``GET /health``: what is loaded.
* ``GET /segments?bbox=minlon,minlat,maxlon,maxlat&min_pct=&limit=``: ranked segments as
  GeoJSON (WGS84), most anomalous first.
* ``GET /segments/{segment_id}``: one segment (URL-encode ``#`` and spaces).
* ``GET /points/{pid}/series``: the displacement series of one EGMS point.

Needs the ``api`` extra and a screening layer from ``tjale export``.
"""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import polars as pl
from fastapi import FastAPI, HTTPException, Query

from tjale import config, screening


def create_app(layer: gpd.GeoDataFrame | None = None, series_dir: Path | None = None,
               release: str = "2020-2025") -> FastAPI:
    app = FastAPI(title="Tjäle screening API", version="0.1.0",
                  description="EGMS ground-motion anomalies along Swedish corridors. "
                              "Values: Copernicus EGMS; geometry: OpenStreetMap (ODbL).")
    state: dict = {"layer": layer, "series_dir": series_dir}

    def get_layer() -> gpd.GeoDataFrame:
        if state["layer"] is None:
            state["layer"] = screening.load_all(release)
        return state["layer"]

    def series_dir_() -> Path:
        return state["series_dir"] or (config.data_dir() / "interim" / "egms" / release
                                       / "L2B" / "series")

    def features(gdf: gpd.GeoDataFrame) -> dict:
        return json.loads(gdf.to_crs("EPSG:4326").to_json(drop_id=True))

    @app.get("/health")
    def health() -> dict:
        gdf = get_layer()
        return {"status": "ok", "release": release, "segments": len(gdf),
                "regions": sorted(gdf["region"].unique().tolist())}

    @app.get("/segments")
    def segments(
        bbox: str | None = Query(None, description="min_lon,min_lat,max_lon,max_lat"),
        min_pct: float = Query(0.0, ge=0, le=100),
        confirmed_only: bool = False,
        limit: int = Query(100, ge=1, le=5000),
    ) -> dict:
        gdf = get_layer()
        if bbox:
            try:
                box = tuple(float(v) for v in bbox.split(","))
                assert len(box) == 4
            except (ValueError, AssertionError) as err:
                raise HTTPException(422, "bbox must be four numbers") from err
            gdf = screening.bbox_filter(gdf, box)
        gdf = gdf[gdf["pct"] >= min_pct]
        if confirmed_only:
            gdf = gdf[gdf["confirmed"]]
        return features(gdf.sort_values("pct", ascending=False).head(limit))

    @app.get("/segments/{segment_id:path}")
    def segment(segment_id: str) -> dict:
        gdf = get_layer()
        hit = gdf[gdf["segment_id"] == segment_id]
        if hit.empty:
            raise HTTPException(404, f"unknown segment {segment_id!r}")
        return features(hit)

    @app.get("/points/{pid}/series")
    def point_series(pid: str) -> dict:
        d = series_dir_()
        if not d.exists():
            raise HTTPException(503, "no series data on this server")
        s = (pl.scan_parquet(d / "*.parquet").filter(pl.col("pid") == pid)
             .select("product_id", "date", "disp_mm").sort("date").collect())
        if s.is_empty():
            raise HTTPException(404, f"unknown point {pid!r}")
        return {"pid": pid, "product_id": s["product_id"][0],
                "dates": [str(d) for d in s["date"]], "disp_mm": s["disp_mm"].to_list()}

    return app


app = create_app()
