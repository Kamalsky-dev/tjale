import geopandas as gpd
import numpy as np
from shapely.geometry import LineString

from tjale import h3, screening


def test_layer_picks_largest_anomaly_and_confirms_same_sign_pairs():
    # s1: two ascending tracks both alert with the same sign -> confirmed
    # s2: alerts on two ascending tracks with opposite signs -> not confirmed
    # s3: one alert only
    prod = np.array(["explorer_A1", "explorer_A2", "explorer_D1"] * 3)
    seg = np.repeat(["s1", "s2", "s3"], 3)
    value = np.array([-12.0, -9.0, 1.0, 8.0, -7.0, 0.5, 0.2, 6.0, -0.3])
    alert = np.array([True, True, False, True, True, False, False, True, False])
    tab = h3.AlertTable(prod, seg, np.array([p[9] for p in prod]), np.array(["road"] * 9),
                        np.array(["b"] * 9), alert, np.sign(value), value)
    geo = gpd.GeoDataFrame({"segment_id": ["s1", "s2", "s3", "s4"],
                            "corridor": "E6", "kind": "road",
                            "chainage_start_m": [0.0, 100.0, 200.0, 300.0]},
                           geometry=[LineString([(i, 0), (i + 1, 0)]) for i in range(4)],
                           crs="EPSG:3006")
    out = screening.layer(tab, geo).set_index("segment_id")
    assert list(out.index) == ["s1", "s2", "s3"]  # ranked; s4 has no data
    assert out.loc["s1", "s_v"] == -12.0 and out.loc["s1", "best_track"] == "A1"
    assert out.loc["s1", "confirmed"] and not out.loc["s2", "confirmed"]
    assert not out.loc["s3", "confirmed"] and out.loc["s3", "n_tracks"] == 3
    assert out.loc["s1", "pct"] == 100.0
