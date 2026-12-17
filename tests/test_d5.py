from datetime import date, timedelta

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tjale import detect as dt  # noqa: E402
from tjale.dl import d5  # noqa: E402


def _tracks(n=200, seed=0, drift=False):
    rng = np.random.default_rng(seed)
    dates, d = [], date(2021, 3, 1)
    while d <= date(2025, 11, 1):
        if 3 <= d.month <= 11:
            dates.append(d)
        d += timedelta(days=12)
    st = dt.SegTrack("explorer_A1-x", [f"s{i}" for i in range(n)],
                     rng.uniform(0, 30000, n), rng.uniform(0, 30000, n), dates,
                     dt.draw_t0(dates, n, np.random.default_rng(0)), kinds=["rail"] * n)
    R = rng.normal(0, 1.2, (n, len(dates)))
    R[:, rng.random(len(dates)) < 0.05] = np.nan
    st.R["B1"] = R
    return [st]


def test_series_set_matches_a4_validity_and_t0():
    tracks = _tracks()
    s = d5.series_set(tracks)
    st = tracks[0]
    mon = st.mon
    assert len(s) == len(st.keys)
    first_mon = int(np.argmax(mon))
    assert (s.t0_step == first_mon + st.t0_idx).all()
    assert s.mon[:, first_mon].all() and not s.mon[:, first_mon - 1].any()
    assert s.static.shape == (len(s), d5.N_FEATURES - 2, len(st.dates))


def test_tcn_is_causal():
    model = d5.CausalTCN().eval()
    x = torch.randn(2, d5.N_FEATURES, 80)
    y1 = model(x)
    x2 = x.clone()
    x2[:, :, 50:] += 5.0
    y2 = model(x2)
    assert torch.allclose(y1[:, :50], y2[:, :50], atol=1e-6)
    assert not torch.allclose(y1[:, 50:], y2[:, 50:])


def test_augment_labels_start_at_t0_and_clean_series_unchanged():
    s = d5.series_set(_tracks())
    rows = np.arange(len(s))
    t = d5._tensors(s, rows, "cpu")
    gen = torch.Generator().manual_seed(0)
    z, y = d5.augment(t["z"], t["mon"], t["tyear"], t["sigma"], d5.TrainConfig(), gen)
    injected = y.sum(1) > 0
    same = torch.isnan(z) | (z == t["z"])
    assert same[~injected].all()
    assert 0.3 < injected.float().mean() < 0.7
    # labels are a step function inside the monitoring period
    for r in torch.nonzero(injected)[:20, 0]:
        on = torch.nonzero(y[r])[:, 0]
        assert t["mon"][r, on[0]] and (y[r, on[0]:] == 1).all()


def test_short_training_learns_to_detect_large_changes():
    s = d5.series_set(_tracks(n=400, seed=1))
    cfg = d5.TrainConfig(epochs=15, width=16)
    model, hist = d5.train_model(s, np.arange(300), cfg, seed=0, device="cpu")
    assert hist[-1] < hist[0]
    sc = d5.a4_scores(model, s, np.arange(300, 400), "cpu")
    sub = d5.SeriesSet(*(getattr(s, f)[300:] for f in
                         ("keys", "segment", "block", "exposure_km_yr", "z", "mon", "tyear",
                          "day", "static", "sigma", "t0_step", "x", "y")))
    p = d5.pooled(sub, sc)
    # at the threshold that keeps false alarms on clean series ≤ 10%, a 40 mm/yr change
    # is found far more often than chance
    fa = p.alarms.mean(axis=0)
    i = int(np.argmax(fa <= 0.1))
    assert p.detected[40.0][:, i].mean() > 0.6
    # delays are non-negative where detected
    assert np.nanmin(p.delay) >= 0


def test_folds_keep_segments_together():
    s = d5.series_set(_tracks(n=300))
    f = d5.fold_of_segments(s, 5)
    assert set(f) == set(range(5))
    for g in np.unique(s.segment):
        assert len(set(f[s.segment == g])) == 1
