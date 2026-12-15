from datetime import date, timedelta

import numpy as np
import pytest

from tjale import detect as dt


def test_cusum_alarms_at_step_and_resets():
    z = np.zeros((1, 20))
    z[0, 10:] = 2.0  # each step adds 2 - 0.5 = 1.5 to the upper sum
    alarms, first = dt.run_detector("cusum", z, np.array([3.0]), t0_idx=np.array([10]))
    assert first[0, 0] == 11  # 1.5 at t=10, 3.0 at t=11
    assert alarms[0, 0] == 5  # resets: alarms at 11, 13, 15, 17, 19


def test_cusum_skips_missing_and_is_two_sided():
    z = np.array([[-2.0, np.nan, -2.0, np.nan, -2.0]])
    alarms, _ = dt.run_detector("cusum", z, np.array([4.0]))
    assert alarms[0, 0] == 1  # lower sum 1.5, 3.0, 4.5 across the gaps


def test_cusum_false_alarm_rate_matches_theory():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(2000, 100))
    alarms, _ = dt.run_detector("cusum", z, np.array([4.0]))
    # Two-sided CUSUM k=0.5, h=4: in-control ARL ≈ 168 samples (one-sided ≈ 336).
    rate = alarms.sum() / z.size
    assert 1 / 168 * 0.7 < rate < 1 / 168 * 1.4


def test_d1_needs_two_consecutive_same_sign():
    z = np.array([[3.0, -3.0, 3.0, np.nan, 3.0, 0.0, 3.0, 3.0]])
    alarms, first = dt.run_detector("z2", z, np.array([2.5]), t0_idx=np.array([0]))
    assert alarms[0, 0] == 2  # (2, 4) across the gap, then (6, 7)
    assert first[0, 0] == 4


def test_neighbour_difference_removes_common_mode():
    rng = np.random.default_rng(1)
    common = rng.normal(0, 5, 50)
    x = np.array([0.0, 500, 900, 1300, 5000])
    y = np.zeros(5)
    R = common[None, :] + rng.normal(0, 0.1, (5, 50))
    R[0, 30:] += 10.0
    D = dt.neighbour_difference(R, x, y)
    assert np.isnan(D[4]).all()  # no neighbours in 300-1500 m
    assert np.abs(D[0, :30]).max() < 1.0 and np.abs(D[0, 30:] - 10).max() < 1.0


def test_median_series_requires_two_points_per_date():
    resid = np.array([[1.0, np.nan], [3.0, np.nan], [5.0, 2.0]])
    out = dt.median_series(resid, {"s": np.array([0, 1, 2])}, ["s"])
    assert out[0, 0] == 3.0 and np.isnan(out[0, 1])


def test_pick_h_takes_largest_threshold_reaching_target():
    rec = np.array([[1.0, 0.9, 0.8, 0.5], [0.7, 0.6, 0.5, 0.4]])
    assert dt.pick_h(rec, 0.8).tolist() == [2, -1]


def _segtrack(n=60, seed=0):
    rng = np.random.default_rng(seed)
    dates, d = [], date(2021, 3, 1)
    while d <= date(2025, 11, 1):
        if 3 <= d.month <= 11:
            dates.append(d)
        d += timedelta(days=6)
    st = dt.SegTrack("p", [f"s{i}" for i in range(n)], rng.uniform(0, 20000, n),
                     rng.uniform(0, 20000, n), dates,
                     dt.draw_t0(dates, n, np.random.default_rng(0)))
    st.R["B1"] = rng.normal(0, 1.5, (n, len(dates)))
    st.R["B2p"] = st.R["B1"].copy()
    return st


def test_scores_recall_grows_with_injected_velocity_and_t0_leaves_tail():
    st = _segtrack()
    mon = [d for d in st.dates if d >= dt.SPLIT]
    assert all((mon[-1] - mon[i]).days >= dt.MIN_TAIL_DAYS for i in st.t0_idx)
    sc = dt.scores(st, "B1", "D2")
    h_i = int(np.searchsorted(dt.H_GRID["D2"], 5.0))
    rec = [(sc[f"first_{dv:g}"][:, h_i] >= 0).mean() for dv in dt.DV]
    assert rec == sorted(rec) and rec[-1] > 0.9


def test_paired_bootstrap_of_identical_arms_is_zero():
    from tjale.h1 import compare, pool

    st = _segtrack(n=120)
    a, b = pool([st], "B1", "D2"), pool([st], "B2p", "D2")
    res = compare(a, b, "D2")
    assert res["estimate"] == pytest.approx(0.0) and res["ci_low"] == res["ci_high"] == 0.0
    assert dt.h1_verdict([res]) == "mixed / no difference"
