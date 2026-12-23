"""A8 forecasting on synthetic series: no leakage, exact fallbacks, scoring rules."""

from datetime import date, timedelta

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tjale.baselines import years_since_t0  # noqa: E402
from tjale.dl import forecast as fc  # noqa: E402

CFG = fc.ForecastConfig(width=8, dilations=(1, 2, 4), hidden=16, batch=64, lr=5e-3,
                        epoch_grid=(1, 2), seeds=(0,))


def _dates(step=12, start=date(2021, 3, 1)):
    out, d = [], start
    while d <= date(2025, 11, 1):
        if 3 <= d.month <= 11:
            out.append(d)
        d += timedelta(days=step)
    return out


def _set(n=60, seed=0, noise=1.0, curve=None):
    rng = np.random.default_rng(seed)
    parts = []
    for k, step in enumerate((12, 14)):  # two products with different calendars
        dates = _dates(step)
        t = years_since_t0(dates)
        v, a = rng.normal(0, 3, (n, 1)), rng.uniform(0, 2, (n, 1))
        Y = v * t + a * np.cos(2 * np.pi * t) + rng.normal(0, noise, (n, len(t)))
        if curve is not None:
            Y = Y + curve(t, rng, n)
        parts.append({"product": f"p{k}", "segment": [f"s{i}" for i in range(n)],
                      "x": rng.uniform(0, 30000, n), "y": rng.uniform(0, 30000, n),
                      "dates": dates, "Y": Y})
    return fc.make_set(parts)


def test_origins_stop_one_month_before_the_cutoff():
    o = fc.training_origins(fc.HINDCAST)
    assert o[0] == date(2022, 10, 1) and o[-1] == date(2023, 12, 1) and len(o) == 15
    assert fc.training_origins(fc.TEST)[-1] == date(2024, 12, 1)


def test_simple_forecasts_recover_a_noiseless_line_plus_sinusoid():
    s = _set(noise=0.0)
    f = fc.fit_origin(s, fc.TEST)
    mask = fc.target_mask(s, fc.TEST, date(2026, 1, 1))
    out = fc.simple_forecasts(s, f)
    assert np.nanmax(fc.mae(s, out["B1"], mask)) < 1e-6
    assert np.nanmax(fc.mae(s, out["B1L"], mask)) < 1e-6
    assert np.nanmedian(fc.mae(s, out["P"], mask)) > 0.5
    assert (f.sigma == fc.SIGMA_MIN).all()


def test_persistence_and_shift_use_the_last_five_acquisitions_before_the_origin():
    s = _set()
    f = fc.fit_origin(s, fc.TEST)
    i = 3
    before = np.flatnonzero(s.day[s.cal[i]] < fc._day(fc.TEST))[-fc.LAST_K:]
    assert f.last[i] == pytest.approx(np.median(s.Y[i, before]))
    line = fc.simple_forecasts(s, f)["B1"][i, before]
    assert f.shift[i] == pytest.approx(np.mean(s.Y[i, before] - line))


def test_untrained_network_is_exactly_b1():
    s = _set()
    f = fc.fit_origin(s, fc.TEST)
    p = fc.predict(fc.Forecaster(CFG), fc.Tensors(s, [f], "cpu"), 0)
    real = s.day[s.cal] < fc.PAD_DAY
    assert np.allclose(p[real], fc.simple_forecasts(s, f)["B1"][real], atol=1e-4)


def _perturb_after(s, origin):
    other = _set()
    other.Y = s.Y.copy()
    late = s.day[s.cal] >= fc._day(origin)
    other.Y[late] += 100.0
    return other


def test_no_model_sees_anything_from_the_cutoff_on():
    """Change every value from 2025 on: training, fits and forecasts must not move."""
    s = _set()
    out = []
    for data in (s, _perturb_after(s, fc.TEST)):
        stage, models = fc.final(data, CFG, 2, "cpu")
        out.append((stage, [p.detach().numpy().copy() for p in models[0].parameters()]))
    for a, b in zip(out[0][1], out[1][1], strict=True):
        assert np.array_equal(a, b)
    for m in (*fc.SIMPLE, fc.LEARNED):
        assert np.array_equal(out[0][0].forecast[m], out[1][0].forecast[m])


def test_hindcast_does_not_see_2024():
    s = _set()
    a, _, _ = fc.hindcast(s, CFG, "cpu", log=lambda *_: None)
    b_set = _perturb_after(s, fc.HINDCAST)
    fits = [fc.fit_origin(b_set, o) for o in fc.training_origins(fc.HINDCAST)]
    m, _ = fc.train(b_set, fc.Tensors(b_set, fits, "cpu"), fc.HINDCAST, 1, CFG, 0)
    p = fc.predict(m, fc.Tensors(b_set, [fc.fit_origin(b_set, fc.HINDCAST)], "cpu"), 0)
    first, _ = fc.train(s, fc.Tensors(s, [fc.fit_origin(s, o) for o in
                                          fc.training_origins(fc.HINDCAST)], "cpu"),
                        fc.HINDCAST, 1, CFG, 0)
    q = fc.predict(first, fc.Tensors(s, [fc.fit_origin(s, fc.HINDCAST)], "cpu"), 0)
    assert np.array_equal(p, q)
    assert a.origin == fc.HINDCAST


def test_the_network_learns_a_shared_pattern_that_b1_misses():
    """Every series decelerates the same way, so past origins teach the next year."""
    def slow_down(t, rng, n):
        return 15 * np.exp(-t / 1.2) * rng.uniform(0.7, 1.3, (n, 1))

    s = _set(n=150, noise=0.5, curve=slow_down)
    cfg = fc.ForecastConfig(width=8, dilations=(1, 2, 4), hidden=16, batch=64, lr=5e-3)
    stage, _ = fc.final(s, fc.ForecastConfig(**{**cfg.__dict__, "seeds": (0,)}), 25, "cpu")
    e = {m: np.nanmean(fc.mae(s, v, stage.mask)) for m, v in stage.forecast.items()}
    assert e["TCN"] < 0.8 * e["B1"]


def test_conformal_quantile_and_interval_stats():
    rng = np.random.default_rng(0)
    score, bins = np.abs(rng.normal(size=8000)), np.repeat([0, 1, 2, 3], 2000)
    q = fc.conformal_quantiles(score, bins)
    assert np.allclose(q, 1.645, atol=0.12)
    score[2000:2100] += 50.0  # bin 1, cut to 100 scores: too few for its own quantile
    small = fc.conformal_quantiles(score[:2100], bins[:2100])
    assert small[1] == small[2] == small[3] and small[0] < small[1] < 50.0
    st = fc.interval_stats(np.array([0.0, 3.0]), np.zeros(2), np.full(2, 2.0))
    assert st["coverage"] == 0.5 and st["width_mm"] == 4.0
    assert st["interval_score"] == pytest.approx(4.0 + 0.5 * 20 * 1.0)


def test_lead_bins():
    s = _set(n=2)
    b = fc.lead_bin(s, fc.TEST)
    lead = s.day[s.cal] - fc._day(fc.TEST)
    assert set(b[(lead >= 0) & (lead <= 90)]) == {0}
    assert set(b[(lead >= 271) & (lead <= 366)]) == {3}


def test_verdict_rules():
    better, neg, none = "TCN better", "negligible", "no detectable difference"
    assert fc.overall([better, better]) == "TCN better"
    assert fc.overall([neg, none]) == "no material difference"
    assert fc.overall([better, neg]) == "mixed"
    assert fc.h4_verdict([neg, "simple model better"]) == "supported"
    assert fc.h4_verdict([better, neg]) == "mixed"
    assert fc.h4_verdict([better, better]) == "not supported"
    block = np.repeat(np.arange(20), 5).astype(str)
    r = fc.compare(np.full(100, 2.0), np.full(100, 1.5), block)
    assert r["verdict"] == "TCN better" and r["estimate"] == pytest.approx(0.5)
    assert fc.compare(np.full(100, 1.5), np.full(100, 2.0), block)["verdict"] == (
        "simple model better")


def test_motion_class_uses_only_data_before_the_origin():
    def bend(t, rng, n):
        q = np.zeros((n, 1))
        q[:5] = 4.0  # mm/yr² / 2 -> acceleration 8
        return q * t**2

    s = _set(n=60, noise=0.3, curve=bend)
    s.x[:], s.y[:] = 100.0, 100.0  # one block, so the group median is meaningful
    cls, v, acc = fc.motion_class(s)
    assert (cls[:5] == "non-linear").all() and (cls[60:65] == "non-linear").all()
    assert set(cls) <= {"stable", "trending", "non-linear"}
    cls2, _, _ = fc.motion_class(_with(s, _perturb_after(s, fc.TEST).Y))
    assert (cls == cls2).all()


def _with(s, Y):
    return fc.ForecastSet(s.product, s.segment, s.x, s.y, s.cal, Y, s.day, s.t, s.n_dates,
                          s.products)


def test_own_line_error_is_zero_for_a_line():
    s = _set(noise=0.0)
    s.Y = 3.0 * s.t[s.cal]
    s.Y[s.day[s.cal] >= fc.PAD_DAY] = np.nan
    e = fc.own_line_error(s, fc.target_mask(s, fc.TEST, date(2026, 1, 1)))
    assert np.nanmax(e) < 1e-6


def test_report_and_page_data_match_the_scored_forecasts(tmp_path, monkeypatch):
    """The page must show what was scored: decode its files and compare."""
    import json

    from tjale import config
    from tjale.dl import forecast_report as fr

    def bend(t, rng, n):
        q = np.zeros((n, 1))
        q[::6] = 4.0
        return q * t**2

    s = _set(n=60, noise=1.0, curve=bend)
    monkeypatch.setattr(fc, "build_set", lambda *a, **k: s)
    monkeypatch.setattr(fc, "ForecastConfig", lambda: CFG)
    monkeypatch.setattr(fr, "device_name", lambda: "cpu")
    monkeypatch.setattr(config, "repo_root", lambda: tmp_path)
    monkeypatch.setattr(config, "data_dir", lambda: tmp_path / "data")
    (tmp_path / "reports" / "figures").mkdir(parents=True)

    text = fr.run(["a", "b"]).read_text(encoding="utf-8")
    dump = json.loads((tmp_path / "reports" / "a8_forecast_2020-2025.json").read_text())
    assert f"**Verdict (A8 rule): {dump['verdict_primary']}.**" in text
    assert (tmp_path / "reports" / "figures" / "a8_forecast_2020-2025.png").exists()

    folder = tmp_path / "docs" / "forecast" / "data"
    meta = json.loads((folder / "a.json").read_text(encoding="utf-8"))
    z = np.load(fr.arrays_path("a", "2020-2025"))
    for c, tr in enumerate(meta["tracks"]):
        rows = np.flatnonzero(s.cal == c)
        n, first = len(tr["dates"]), tr["first"]
        assert tr["dates"][first] >= "2025-01-01" > tr["dates"][first - 1]
        raw = (folder / tr["file"]).read_bytes()
        size = 20 + 2 * (n + n - first)
        assert len(raw) == size * len(rows) and tr["segments"] == s.segment[rows].tolist()
        i = 7
        rec = raw[i * size:(i + 1) * size]
        a, v, k, q, sigma = np.frombuffer(rec[:20], "<f4")
        ints = np.frombuffer(rec[20:], "<i2") / 10
        t = s.t[c, :n]
        b1 = a + v * t + k * np.cos(2 * np.pi * t) + q * np.sin(2 * np.pi * t)
        row = rows[i]
        assert np.allclose(ints[:n], s.Y[row, :n], atol=0.051)
        assert np.allclose(ints[n:], z["f_TCN"][row, first:n], atol=0.051)
        assert np.allclose(b1, z["f_B1"][row, :n], atol=1e-3)
        assert sigma == pytest.approx(z["sigma"][row], rel=1e-6)
        assert tr["e_tcn"][i] == pytest.approx(
            np.abs(s.Y[row, first:n] - z["f_TCN"][row, first:n]).mean(), abs=0.0051)
