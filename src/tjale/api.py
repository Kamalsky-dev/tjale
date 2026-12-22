"""A minimal API over the screening layer and the trained detector. It stores nothing.

    uvicorn tjale.api:app            # or: tjale serve

Endpoints:
* ``GET /health``: what is loaded.
* ``GET /segments?bbox=minlon,minlat,maxlon,maxlat&min_pct=&limit=``: ranked segments as
  GeoJSON (WGS84), most anomalous first.
* ``GET /segments/{segment_id}``: one segment (URL-encode ``#`` and spaces).
* ``GET /points/{pid}/series``: the displacement series of one EGMS point.
* ``POST /score``: run the trained D5 detector on the points of one segment.

Needs the ``api`` extra. The ``GET`` data endpoints need a screening layer from
``tjale export`` and answer 503 without one; ``/score`` needs only the ``dl`` extra.
"""

from __future__ import annotations

import json
from datetime import date
from importlib.util import find_spec
from pathlib import Path

import geopandas as gpd
import numpy as np
import polars as pl
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field, FiniteFloat

from tjale import config, screening


class ScoreRequest(BaseModel):
    """All points of one 100 m segment on one EGMS track, on the track's acquisition dates."""

    model: str = Field("west_sweden", description="Region the detector was trained on.")
    dates: list[date] = Field(max_length=2000)
    disp_mm: list[list[FiniteFloat | None]] = Field(
        max_length=500, description="One list per point (at least 3), one value per date, mm; "
                                    "null where missing.")


def create_app(layer: gpd.GeoDataFrame | None = None, series_dir: Path | None = None,
               release: str = "2020-2025") -> FastAPI:
    app = FastAPI(title="Tjäle screening API", version="0.1.0",
                  description="EGMS ground-motion anomalies along Swedish corridors. "
                              "Values: Copernicus EGMS; geometry: OpenStreetMap (ODbL).")
    state: dict = {"layer": layer, "series_dir": series_dir}

    def get_layer() -> gpd.GeoDataFrame:
        if state["layer"] is None:
            try:
                state["layer"] = screening.load_all(release)
            except FileNotFoundError as err:
                raise HTTPException(503, "no screening layer on this server") from err
        return state["layer"]

    def series_dir_() -> Path:
        return state["series_dir"] or (config.data_dir() / "interim" / "egms" / release
                                       / "L2B" / "series")

    def features(gdf: gpd.GeoDataFrame) -> dict:
        return json.loads(gdf.to_crs("EPSG:4326").to_json(drop_id=True))

    @app.get("/health")
    def health() -> dict:
        try:
            gdf = get_layer()
            n, regions = len(gdf), sorted(gdf["region"].unique().tolist())
        except HTTPException:
            n, regions = 0, []
        models = []
        if find_spec("torch"):
            from tjale.dl import serve

            models = serve.available()
        return {"status": "ok", "release": release, "segments": n, "regions": regions,
                "models": models}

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

    @app.post("/score")
    def score(req: ScoreRequest) -> dict:
        if not find_spec("torch"):
            raise HTTPException(503, "scoring needs the dl extra (PyTorch)")
        from tjale.dl import serve

        if req.model not in serve.available():
            raise HTTPException(404, f"unknown model; available: {serve.available()}")
        if any(len(row) != len(req.dates) for row in req.disp_mm):
            raise HTTPException(422, "every point needs one value (or null) per date")
        Y = np.array(req.disp_mm, dtype=float).reshape(len(req.disp_mm), len(req.dates))
        try:
            return serve.scorer(req.model).score(req.dates, Y)
        except ValueError as err:
            raise HTTPException(422, str(err)) from err

    return app


app = create_app()
