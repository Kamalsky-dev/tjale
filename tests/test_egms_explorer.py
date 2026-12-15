"""Explorer stopgap: tile decoding, tree walk and response parsing, offline.

Fixtures mimic the real formats observed on 2026-12-15 (NG3d chunks, ``separate`` JSON).
"""

import gzip
import json
import struct

import numpy as np
import pytest

from tjale.io import egms_explorer as ex
from tjale.io.egms_ingest import split_wide


def _chunk(tag: str, payload: bytes) -> bytes:
    return tag.encode("latin1") + struct.pack(">I", len(payload)) + payload


def make_tile(lonlat, ids, velocity, children=(), wrap=True) -> bytes:
    """Build an NG3d tile like the server's: optional dcmp/gzip wrapper, chunks inside."""
    xyz = ex.lonlat_to_ngv(np.array([p[0] for p in lonlat]), np.array([p[1] for p in lonlat]))
    centre = xyz.mean(axis=0)
    body = b"NG3d\x00\x00\x00\x01"
    body += _chunk("cntr", struct.pack("<3d", *centre))
    body += _chunk("vtx ", (xyz - centre).astype("<f4").tobytes())
    body += _chunk("ipid", np.asarray(ids, ">u8").tobytes())
    body += _chunk("prop", np.asarray(velocity, "<f4").tobytes())
    for idx, east, north, c, half in children:
        f = [*east, *north, 0, 0, 1, *c, half, half, 1.0]
        body += _chunk("ENUb", struct.pack(">i", idx) + struct.pack("<15f", *f))
    if not wrap:
        return body
    packed = gzip.compress(body)
    return b"NG3d\x00\x01\x00\x01dcmp" + struct.pack(">I", len(packed)) + packed


def test_sphere_geometry_round_trip():
    lon, lat = np.array([11.8817, -3.5, 25.0]), np.array([58.0593, 40.2, 68.0])
    back_lon, back_lat = ex.ngv_to_lonlat(ex.lonlat_to_ngv(lon, lat))
    assert np.allclose(back_lon, lon) and np.allclose(back_lat, lat)
    assert np.allclose(np.linalg.norm(ex.lonlat_to_ngv(lon, lat), axis=1), 128.0)


def test_decode_tile_positions_ids_and_children():
    pts = [(11.8817, 58.0593), (11.8900, 58.0600)]
    child = (3, (1, 0, 0), (0, 1, 0), (0.5, 128.0, 0.0), 2.0)
    tile = ex.decode_tile(make_tile(pts, [572069746158996, 7], [-18.1, 1.0], [child]), 5, 2, 3)
    lon, lat = tile.lonlat
    # float32 offsets from a float64 centre: sub-metre on the ground.
    assert np.allclose(lon, [p[0] for p in pts], atol=2e-6)
    assert np.allclose(lat, [p[1] for p in pts], atol=2e-6)
    assert tile.ids.tolist() == [572069746158996, 7]
    assert tile.velocity[0] == pytest.approx(-18.1, abs=1e-5)
    (c,) = tile.children
    assert ex.child_address(tile, c) == (6, 5, 7)  # index 3 = north-east


def test_parse_accepts_plain_gzip_and_rejects_junk():
    raw = make_tile([(10, 50)], [1], [0.0], wrap=False)
    assert "ipid" in ex.parse_ng3d(gzip.compress(raw))
    with pytest.raises(ValueError):
        ex.parse_ng3d(b"\x00" * 32)


def test_box_overlap_uses_local_east_north_square():
    centre = ex.lonlat_to_ngv(12.0, 58.0)
    up = centre / np.linalg.norm(centre)
    east = np.cross([0, 1, 0], up)
    east /= np.linalg.norm(east)
    north = np.cross(up, east)
    box = ex.ChildBox(0, east, north, centre, half_east=0.2, half_north=0.2)  # ~10 km half
    near = ex.bbox_outline((11.98, 57.99, 12.02, 58.01))
    far = ex.bbox_outline((14.0, 60.0, 14.1, 60.1))
    assert ex.box_overlaps(box, near, margin=0.0)
    assert not ex.box_overlaps(box, far, margin=0.0)


class FakeClient:
    """Serves a two-level tree: root with one child (index 1, south-east) that is a leaf."""

    def __init__(self):
        root_pts = [(12.0, 58.0)]
        leaf_pts = [(12.0, 58.0), (12.001, 58.001), (13.0, 59.0)]
        centre = ex.lonlat_to_ngv(12.0, 58.0)
        up = centre / np.linalg.norm(centre)
        east = np.cross([0, 1, 0], up)
        east /= np.linalg.norm(east)
        north = np.cross(up, east)
        kid = (1, tuple(east), tuple(north), tuple(centre), 3.0)
        self.tiles = {
            (0, 0, 0): ex.decode_tile(make_tile(root_pts, [1], [0.0], [kid]), 0, 0, 0),
            (1, 0, 1): ex.decode_tile(make_tile(leaf_pts, [1, 2, 3], [-1, -2, -3]), 1, 0, 1),
        }
        self.requested = []

    def tile(self, dataset, lod, y, x):
        self.requested.append((lod, y, x))
        return self.tiles.get((lod, y, x))


def test_walk_returns_leaves_and_index_clips_to_bbox():
    client = FakeClient()
    idx = ex.index_points(client, "D21-066-L2B-2025-release", (11.99, 57.99, 12.01, 58.01))
    assert client.requested == [(0, 0, 0), (1, 0, 1)]
    assert sorted(idx["explorer_id"].to_list()) == [1, 2]  # point 3 lies outside the bbox
    assert idx["dataset"].unique().to_list() == ["D21-066-L2B-2025-release"]


SEPARATE = {
    "labels": {"20": "20210408", "21": "20210414", "82": "20220415"},
    "count": 1,
    "series": 1,
    "download": None,
    "measurements": {
        "572069746158996_u64": [20, -3.3, 21, -2.4, 82, -15.0],
        "7_u64": [21, 1.0],
    },
    "metadata": {
        "labels": ["egms_pid", "mp_type", "latitude", "longitude", "temporal_coherence",
                   "los_east", "mean_velocity"],
        "metadata": {
            "572069746158996_u64": ["44584559863140916_u64", 0, 58.0593, 11.8817, 0.62, 0.617,
                                    -18.1],
            "7_u64": ["99_u64", 0, 58.06, 11.89, 0.9, 0.61, 1.0],
        },
    },
}


def test_payload_to_wide_matches_official_csv_shape():
    wide = ex.payload_to_wide(json.loads(json.dumps(SEPARATE)))
    assert wide.columns[:2] == ["pid", "explorer_id"]
    assert wide.columns[-3:] == ["20210408", "20210414", "20220415"]
    row = wide.filter(wide["pid"] == "44584559863140916").to_dicts()[0]
    assert row["explorer_id"] == 572069746158996 and row["mean_velocity"] == -18.1
    assert row["20220415"] == -15.0
    other = wide.filter(wide["pid"] == "99").to_dicts()[0]
    assert other["20210408"] is None and other["20210414"] == 1.0

    meta = ex.dataset_meta({"name": "D21-066-L2B-2025-release", "group": "x"})
    points, series = split_wide(wide, "2020-2025", "explorer_test", meta)
    assert points["egms_direction"][0] == "descending" and points["egms_relativeOrbit"][0] == 66
    assert series.height == 4  # 3 + 1 observations; missing dates dropped


def test_datasets_covering_uses_bounding_spheres():
    cat = [
        {"name": "D21-066-L2B-2025-release", "group": "CALIBRATED (Level 2B).Descending",
         "bounding_spheres": [[[11.9, 58.0, 0, 50_000]]]},
        {"name": "A02-075-L2B-2025-release", "group": "CALIBRATED (Level 2B).Ascending",
         "bounding_spheres": [[[-5.0, 40.0, 0, 50_000]]]},
        {"name": "EGMS-ORTHO-U-2025-release", "group": "ORTHO (Level 3)",
         "bounding_spheres": [[[11.9, 58.0, 0, 5_000_000]]]},
    ]
    hits = ex.datasets_covering(cat, (11.7, 57.95, 12.35, 58.3), "CALIBRATED (Level 2B)")
    assert [h["name"] for h in hits] == ["D21-066-L2B-2025-release"]
