import geopandas as gpd
import pytest
from shapely.geometry import LineString

from tjale.segments import assign_points, cut_segments, reference_lines

CRS = "EPSG:3006"


@pytest.fixture
def dual_carriageway_and_rail():
    """A 1 km motorway mapped as two ways 30 m apart, plus a single-track railway."""
    return gpd.GeoDataFrame(
        {
            "kind": ["road", "road", "rail"],
            "cls": ["motorway", "motorway", "rail"],
            "ref": ["E 6", "E 6", None],
            "name": [None, None, "Bohusbanan"],
        },
        geometry=[
            LineString([(0, 0), (1000, 0)]),
            LineString([(1000, 30), (0, 30)]),
            LineString([(0, 500), (450, 500)]),
        ],
        crs=CRS,
    )


def test_parallel_carriageways_become_one_reference_line(dual_carriageway_and_rail):
    lines = reference_lines(dual_carriageway_and_rail)
    by_corridor = lines.groupby("corridor")["length_m"].sum()
    assert len(lines[lines.corridor == "E 6"]) == 1
    assert by_corridor["E 6"] == pytest.approx(1000)
    assert by_corridor["Bohusbanan"] == pytest.approx(450)


def test_cut_segments_lengths(dual_carriageway_and_rail):
    segs = cut_segments(reference_lines(dual_carriageway_and_rail), length_m=100)
    rail = segs[segs.corridor == "Bohusbanan"]
    assert len(rail) == 5  # 4 x 100 m + 50 m
    assert rail.geometry.length.round(6).tolist() == [100, 100, 100, 100, 50]
    assert segs["segment_id"].is_unique


def test_assign_points_chainage_and_buffer(dual_carriageway_and_rail):
    lines = reference_lines(dual_carriageway_and_rail)
    pts = gpd.GeoDataFrame(
        geometry=gpd.points_from_xy([250, 950, 320, 500], [15, 10, 505, 250]), crs=CRS
    )
    out = assign_points(pts, lines, buffer_m=50, length_m=100)
    assert sorted(out.index) == [0, 1, 2]  # the point 250 m from any line is dropped
    e6 = out[out.corridor == "E 6"].sort_index()
    # Chainage runs along whichever carriageway was kept; both directions are valid.
    assert set(e6["seg_idx"]) in ({2, 9}, {7, 0})
    assert out.loc[2, "corridor"] == "Bohusbanan" and out.loc[2, "seg_idx"] == 3
