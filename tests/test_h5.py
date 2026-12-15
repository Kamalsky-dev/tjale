from datetime import date

import polars as pl

from tjale import h5


def test_segment_ranks_and_event_summary():
    cut = date(2023, 9, 22)
    rows = []
    for i in range(100):  # 100 segments, one track, one 5 km block; v = i mm/yr
        rows.append({"product_id": "p", "segment_id": f"S/{i:05d}", "x": 1.0, "y": 1.0,
                     "cut": cut, "v": float(i), "z_recent": float(-i)})
    rows.append({"product_id": "p", "segment_id": h5.EVENT_ZONE[0], "x": 1.0, "y": 1.0,
                 "cut": cut, "v": 500.0, "z_recent": 0.0})
    ranks = h5.segment_ranks(pl.DataFrame(rows))
    top = ranks.sort("pct_S_v", descending=True).row(0, named=True)
    assert top["segment_id"] == h5.EVENT_ZONE[0] and top["pct_S_v"] == 100.0
    s = h5.event_summary(ranks).row(0, named=True)
    assert s["best_pct_S_v"] == 100.0 and s["top1_S_v"] and s["pre_failure"]
    assert s["n_segments"] == 101 and s["n_event_segments"] == 1


def test_cut_dates_include_day_before_failure_and_are_monthly():
    cuts = h5.cut_dates(date(2023, 12, 1))
    assert h5.LAST_PREREG_CUT in cuts and cuts[0] == date(2022, 6, 1)
    assert cuts == sorted(cuts) and len(cuts) == 20
