from datetime import date

import geopandas as gpd
import polars as pl
import pytest
from shapely.geometry import LineString

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from tjale.api import create_app  # noqa: E402


@pytest.fixture()
def client(tmp_path):
    # two segments near Stenungsund (SWEREF99 TM), one far away
    layer = gpd.GeoDataFrame({
        "region": ["west_sweden"] * 3,
        "segment_id": ["E 6#0/00135", "E 6#0/00136", "rail#0/00001"],
        "s_v": [-16.0, 1.0, 3.0], "pct": [99.9, 40.0, 80.0], "n_tracks": [1, 4, 2],
        "confirmed": [False, False, True],
    }, geometry=[LineString([(313000, 6434000), (313100, 6434000)]),
                 LineString([(313100, 6434000), (313200, 6434000)]),
                 LineString([(400000, 6500000), (400100, 6500000)])], crs="EPSG:3006")
    series = tmp_path / "series"
    series.mkdir()
    pl.DataFrame({"pid": ["p1", "p1", "p2"], "product_id": ["A", "A", "A"],
                  "date": [date(2024, 1, 1), date(2024, 1, 13), date(2024, 1, 1)],
                  "disp_mm": [0.0, -1.5, 2.0]}).write_parquet(series / "x.parquet")
    return TestClient(create_app(layer, series))


def test_health(client):
    r = client.get("/health").json()
    assert r["status"] == "ok" and r["segments"] == 3


def test_segments_ranked_and_filtered(client):
    feats = client.get("/segments").json()["features"]
    assert [f["properties"]["segment_id"] for f in feats] == [
        "E 6#0/00135", "rail#0/00001", "E 6#0/00136"]
    lon, lat = feats[0]["geometry"]["coordinates"][0]
    assert 11 < lon < 13 and 57 < lat < 59  # served in WGS84
    near = client.get("/segments", params={"bbox": "11.5,57.9,12.2,58.2"}).json()["features"]
    assert {f["properties"]["segment_id"] for f in near} == {"E 6#0/00135", "E 6#0/00136"}
    conf = client.get("/segments", params={"confirmed_only": True}).json()["features"]
    assert [f["properties"]["segment_id"] for f in conf] == ["rail#0/00001"]
    assert client.get("/segments", params={"bbox": "1,2,3"}).status_code == 422


def test_one_segment_and_point_series(client):
    r = client.get("/segments/E%206%230/00135")
    assert r.status_code == 200 and r.json()["features"][0]["properties"]["s_v"] == -16.0
    assert client.get("/segments/nope").status_code == 404
    s = client.get("/points/p1/series").json()
    assert s["dates"] == ["2024-01-01", "2024-01-13"] and s["disp_mm"] == [0.0, -1.5]
    assert client.get("/points/zzz/series").status_code == 404
