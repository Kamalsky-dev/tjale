from datetime import date

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tests.test_d5 import _tracks  # noqa: E402
from tjale import detect as dt  # noqa: E402
from tjale.dl import a7, d5  # noqa: E402


def _set(n=120, seed=0):
    return d5.series_set(_tracks(n, seed))


def test_displacement_shapes():
    s = _set(20)
    t0 = s.t0_step
    rows = np.arange(len(s))
    for shape, size in (("ramp", 10.0), ("step", 10.0), ("settlement", 10.0), ("seasonal", 5.0)):
        d = a7.displacement(shape, size, s.tyear, s.day, t0)
        before = np.arange(d.shape[1])[None, :] < t0[:, None]
        assert np.allclose(d[before], 0.0), shape
    step = a7.displacement("step", 10.0, s.tyear, s.day, t0)
    assert np.allclose(step[rows, t0], -10.0)
    settle = a7.displacement("settlement", 10.0, s.tyear, s.day, t0)
    assert (settle <= 0).all() and settle.min() > -10.0
    assert np.allclose(settle[rows, t0], 0.0)
    seas = a7.displacement("seasonal", 5.0, s.tyear, s.day, t0)
    assert np.abs(seas).max() <= 5.0 + 1e-9
    assert np.allclose(seas[rows, t0], 0.0)  # continuous at t0


def test_classic_scores_reproduce_a4_detector():
    tracks = _tracks(150)
    st = tracks[0]
    s = d5.series_set(tracks)
    ref = dt.scores(st, "B1", "D2")
    sc = a7.classic_scores("D2", s, np.arange(len(s)), [a7.Inj("ramp", 10.0)])
    assert np.array_equal(sc["clean"], ref["alarms"] > 0)
    assert np.array_equal(sc["ramp_10"], ref["first_10"] >= 0)
    np.testing.assert_allclose(sc["delay:ramp_10"], ref["delay_days"], equal_nan=True)


def test_split_at_and_truncate():
    with a7.split_at(date(2023, 1, 1)):
        s_tf = d5.series_set(_tracks(50))
    assert date(2024, 1, 1) == dt.SPLIT
    first_mon = np.argmax(s_tf.mon[0])
    assert s_tf.day[0, first_mon] >= np.datetime64("2023-01-01", "D").astype(np.int64)
    cut = a7.truncate(s_tf)
    late = cut.day >= np.datetime64("2024-01-01", "D").astype(np.int64)
    assert np.isnan(cut.z[late]).all() and not cut.mon[late].any()
    assert ((np.isfinite(cut.z) & cut.mon).sum(axis=1) >= 3).all()


def test_train_folds_follow_test_blocks():
    s = _set(120)
    folds = d5.fold_of_segments(s, 5)
    same = a7.train_folds(s, s, 5)
    assert np.array_equal(same, folds)
    far = a7.subset(s, np.arange(10))
    far.x = far.x + 1e7  # blocks no test series uses
    far.segment = np.array([f"other{i}" for i in range(len(far))])
    assert (a7.train_folds(far, s, 5) == -1).all()


def test_recall_at_budget_picks_most_sensitive_threshold_within_budget():
    # 4 series, 3 thresholds (ascending); exposure 1 km-yr each -> FA = 25 per alarm
    clean = np.array([[1, 1, 0], [1, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=bool)
    det = np.array([[1, 1, 1], [1, 1, 0], [1, 0, 0], [1, 0, 0]], dtype=bool)
    exp = np.ones(4)
    W = np.ones((1, 4))
    inv = np.arange(4)
    # FA per threshold: 50, 25, 0 per 100 km-yr
    assert a7.recall_at_budget(W, inv, clean, det, exp, budget=30.0)[0] == 0.5
    assert a7.recall_at_budget(W, inv, clean, det, exp, budget=60.0)[0] == 1.0
    assert a7.budget_index(clean, exp, 10.0) == 2


def test_units_share_one_t0_date():
    tracks = _tracks(40)
    st2 = _tracks(40, seed=1)[0]
    st2.product_id = "explorer_A2-y"
    st2.keys = tracks[0].keys  # same segments seen by a second ascending track
    s = d5.series_set(tracks + [st2])
    u = a7.units(s)
    assert len(u.members) > 0
    for m in u.members:
        days = {int(s.day[i, u.t0_step[i]]) for i in m}
        assert len(days) == 1


def test_cross_validated_time_forward_runs():
    s = _set(80)
    with a7.split_at(date(2023, 1, 1)):
        s_tf = a7.truncate(d5.series_set(_tracks(80)))
    cfg = d5.TrainConfig(epochs=1, width=8, dilations=(1, 2))
    sc, logs = a7.cross_validated(s, [a7.Inj("step", 10.0)], "cpu", s_train=s_tf, cfg=cfg,
                                  log=lambda *_: None)
    assert sc["clean"].shape == (len(s), len(d5.H_GRID))
    assert sc["step_10"].shape == sc["clean"].shape
    assert len(logs) == cfg.folds
