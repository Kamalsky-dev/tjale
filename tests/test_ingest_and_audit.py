from datetime import date

import geopandas as gpd
import polars as pl
from shapely.geometry import LineString

from tjale import audit, config
from tjale.io.egms_ingest import describe_csv, ingest_product
from tjale.io.network import elements_to_frame, overpass_query
from tjale.testing import fake_product, sentinel1_dates, write_fake_zip

BBOX = (11.80, 58.02, 11.96, 58.10)
WINTER = frozenset({12, 1, 2, 3})


def test_releases_public_before_landslide():
    names = [r.api_name for r in config.releases_public_before(date(2023, 9, 23))]
    assert names == ["2015-2020", "2015-2021"]


def test_sentinel1_dates_switch_to_12_days():
    ds = sentinel1_dates(date(2021, 6, 1), date(2022, 6, 1))
    pairs = list(zip(ds[:-1], ds[1:], strict=True))
    before = [b - a for a, b in pairs if b < date(2021, 12, 1)]
    after = [b - a for a, b in pairs if a > date(2022, 1, 1)]
    assert {d.days for d in before} == {6}
    assert {d.days for d in after} == {12}


def test_ingest_round_trip(tmp_path):
    dates = sentinel1_dates(date(2019, 1, 1), date(2023, 12, 31), winter_months=WINTER)
    wide = fake_product(50, BBOX, dates, seed=1)
    archive = write_fake_zip(wide, tmp_path / "EGMS_FAKE.zip", "EGMS_FAKE.csv")
    hit = {"direction": "ascending", "relativeOrbit": 146}
    (res,) = ingest_product(archive, tmp_path / "out", "2019-2023", hit)

    assert res.n_points == 50 and res.n_dates == len(dates)
    points = pl.read_parquet(res.points_path)
    series = pl.read_parquet(res.series_path)
    assert {"lat", "lon", "n_obs", "egms_direction"} <= set(points.columns)
    assert points["n_obs"].min() == len(dates)
    assert series.height == 50 * len(dates)
    assert series.schema["date"] == pl.Date
    assert series["release"].unique().to_list() == ["2019-2023"]


def test_manual_download_metadata_from_name_and_los(tmp_path):
    from tjale.io.egms_ingest import hit_from_filename

    meta = hit_from_filename("EGMS_L2b_146_0377_IW2_VV_2019_2023_1.zip")
    assert meta["relativeOrbit"] == 146 and meta["release"] == "2019-2023"
    assert hit_from_filename("something_else.zip") == {}

    dates = sentinel1_dates(date(2020, 4, 1), date(2020, 6, 1))
    wide = fake_product(10, BBOX, dates).with_columns(pl.lit(-0.6).alias("los_east"))
    archive = write_fake_zip(
        wide, tmp_path / "EGMS_L2b_146_0377_IW2_VV_2019_2023_1.zip", "EGMS_L2b_146.csv"
    )
    (res,) = ingest_product(archive, tmp_path / "out", "2019-2023")
    points = pl.read_parquet(res.points_path)
    assert points["egms_direction"][0] == "ascending"
    assert points["egms_direction_inferred"][0] is True
    assert points["egms_relativeOrbit"][0] == 146


def test_describe_csv(tmp_path):
    dates = sentinel1_dates(date(2020, 1, 1), date(2020, 3, 1))
    path = tmp_path / "x.csv"
    fake_product(5, BBOX, dates).write_csv(path)
    info = describe_csv(path)
    assert info["n_date_columns"] == len(dates) and "pid" in info["attribute_columns"]


def test_winter_gaps_are_found_and_flagged():
    ds = sentinel1_dates(date(2019, 1, 1), date(2021, 12, 31), winter_months=WINTER)
    gaps = audit.find_gaps(ds, min_gap_days=30)
    assert gaps.height == 2  # winters 2019/20 and 2020/21 (Jan-Mar 2019 is before the start)
    assert gaps["is_winter"].all()
    assert gaps["days"].min() > 120


def test_revisit_summary_by_year():
    ds = sentinel1_dates(date(2021, 1, 1), date(2022, 12, 31))
    summary = audit.revisit_summary(ds)
    medians = dict(zip(summary["year"].to_list(), summary["median_days"].to_list(), strict=True))
    assert medians[2021] == 6 and medians[2022] == 12


def test_corridor_density_and_points_near():
    crs = "EPSG:3006"
    line = gpd.GeoDataFrame(
        {"kind": ["rail"]}, geometry=[LineString([(0, 0), (1000, 0)])], crs=crs
    )
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy([10, 500, 990, 500], [5, -15, 0, 80]),
                           crs=crs)
    dens = audit.corridor_density(pts, line, buffer_m=20)
    assert dens["n_points"][0] == 3 and dens["points_per_km"][0] == 3.0

    wgs = gpd.GeoDataFrame(geometry=gpd.points_from_xy([11.8789, 11.95], [58.0586, 58.0586]),
                           crs="EPSG:4326").to_crs(crs)
    assert len(audit.points_near(wgs, 11.8789, 58.0586, 500)) == 1


def test_osm_elements_drop_sidings():
    elements = [
        {"type": "way", "id": 1, "tags": {"railway": "rail", "name": "Bohusbanan"},
         "geometry": [{"lon": 11.8, "lat": 58.0}, {"lon": 11.81, "lat": 58.01}]},
        {"type": "way", "id": 2, "tags": {"railway": "rail", "service": "siding"},
         "geometry": [{"lon": 11.8, "lat": 58.0}, {"lon": 11.81, "lat": 58.0}]},
        {"type": "way", "id": 3, "tags": {"highway": "motorway", "ref": "E 6"},
         "geometry": [{"lon": 11.9, "lat": 58.0}, {"lon": 11.9, "lat": 58.02}]},
    ]
    frame = elements_to_frame(elements, exclude_rail_service=["siding"])
    assert sorted(frame["osm_id"]) == [1, 3]
    assert set(frame["kind"]) == {"rail", "road"}


def test_overpass_query_uses_south_west_north_east():
    q = overpass_query((11.7, 57.95, 12.35, 58.3), ["rail"], ["motorway"])
    assert "(57.95,11.7,58.3,12.35)" in q
