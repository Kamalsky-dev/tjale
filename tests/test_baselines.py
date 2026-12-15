from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from tjale.baselines import (
    ProductMatrix,
    add_anomalies,
    block_bootstrap_mean,
    decide,
    design,
    fit_masked,
    s1_scores,
    weather_covariates,
    years_since_t0,
)


def test_fit_masked_equals_per_point_lstsq_with_gaps():
    rng = np.random.default_rng(0)
    t = np.linspace(0, 4, 120)
    X = design("B1", t)
    Y = rng.normal(size=(5, 120)) + (X @ rng.normal(size=(4, 5))).T
    M = rng.random((5, 120)) > 0.2
    M[4, :] = False
    M[4, :3] = True  # too few observations -> NaN
    Y[~M] = np.nan
    beta = fit_masked(X, Y, M)
    for p in range(4):
        ref, *_ = np.linalg.lstsq(X[M[p]], Y[p, M[p]], rcond=None)
        assert np.allclose(beta[p], ref, atol=1e-6)
    assert np.isnan(beta[4]).all()


def test_design_shapes_and_b2_requires_covariates():
    t = np.linspace(0, 1, 10)
    assert design("B0", t).shape == (10, 2)
    assert design("B1", t).shape == (10, 4)
    assert design("B2", t, np.zeros((10, 3))).shape == (10, 5)
    assert design("B2p", t, np.zeros((10, 3))).shape == (10, 7)
    with pytest.raises(ValueError):
        design("B2", t)


def _calendar():
    """6-day acquisitions, March-November only, 2021-2025 (like the Swedish EGMS data)."""
    d, out = date(2021, 3, 1), []
    while d <= date(2025, 11, 30):
        if 3 <= d.month <= 11:
            out.append(d)
        d += timedelta(days=6)
    return out


def _weather(dates_daily, anomaly=None):
    n = len(dates_daily)
    doy = np.array([x.timetuple().tm_yday for x in dates_daily])
    temp = 8 - 10 * np.cos(2 * np.pi * (doy - 15) / 365.25)
    if anomaly is not None:
        temp = temp + anomaly
    rows = []
    for sid in (1, 2):
        rows += [{"variable": "t_mean_c", "date": dd, "value": float(v), "station_id": sid}
                 for dd, v in zip(dates_daily, temp, strict=True)]
        rows += [{"variable": "precip_mm", "date": dd, "value": 2.0, "station_id": sid}
                 for dd in dates_daily]
    daily = pl.DataFrame(rows)
    dd = pl.DataFrame({"station_id": [1] * n, "date": dates_daily, "t_mean_c": temp,
                       "sqrt_addf": np.sqrt(np.clip(-temp, 0, None).cumsum())})
    return daily, dd


def test_weather_covariates_rolling_and_station_mean():
    days = [date(2020, 1, 1) + timedelta(days=i) for i in range(400)]
    daily, dd = _weather(days)
    cov = weather_covariates(daily, dd, clim_period=(days[0], days[-1]))
    row = cov.filter(pl.col("date") == date(2020, 2, 15)).to_dicts()[0]
    assert row["P30"] == pytest.approx(60.0)  # 30 days x 2 mm, same at both stations
    assert cov.filter(pl.col("date") == date(2020, 1, 10))["P30"][0] is None  # window short


def test_s1_prefers_weather_model_when_signal_follows_temperature():
    days = [date(2020, 1, 1) + timedelta(days=i) for i in range(365 * 6)]
    daily, dd = _weather(days)
    cov = weather_covariates(daily, dd, clim_period=(date(2020, 1, 1), date(2020, 12, 31)))
    acq = _calendar()
    T7 = pl.DataFrame({"date": acq}).join(cov, on="date", how="left")["T7"].to_numpy()
    t = years_since_t0(acq)
    rng = np.random.default_rng(1)
    # Thermal-expansion-like signal: displacement follows T7 (non-sinusoidal in time),
    # with a 2025 anomaly in temperature that a sinusoid cannot know about.
    T7 = T7 + np.where(np.array([d.year for d in acq]) == 2025, 4.0, 0.0)
    cov = cov.with_columns(
        pl.when(pl.col("date").dt.year() == 2025).then(pl.col("T7") + 4.0).otherwise(pl.col("T7"))
    )
    Y = np.stack([1.5 * t + 0.4 * T7 + rng.normal(0, 0.5, len(t)) for _ in range(30)])
    pm = ProductMatrix("p", np.array([str(i) for i in range(30)]), acq, Y)
    sc = s1_scores(pm, cov)
    assert (sc["mae_B2"] < sc["mae_B1"]).mean() > 0.9
    assert sc["v_B2"].mean() == pytest.approx(1.5, abs=0.3)


def test_block_bootstrap_and_decision_rule():
    rng = np.random.default_rng(2)
    blocks = np.repeat(np.arange(40), 25)
    vals = 0.5 + rng.normal(0, 1, blocks.size) + np.repeat(rng.normal(0, 0.3, 40), 25)
    res = block_bootstrap_mean(vals, blocks, n_boot=500)
    assert res["n_blocks"] == 40 and res["ci_low"] < res["estimate"] < res["ci_high"]
    assert decide(res) == "second model better"
    assert decide({"estimate": 0.05, "ci_low": 0.01, "ci_high": 0.09}) == "negligible"
    assert decide({"estimate": -0.5, "ci_low": -0.9, "ci_high": -0.2}) == "first model better"
    assert decide({"estimate": 0.3, "ci_low": -0.1, "ci_high": 0.7}) == "no detectable difference"


def test_anomalies_remove_the_climatological_cycle():
    days = [date(2016, 1, 1) + timedelta(days=i) for i in range(365 * 5)]
    doy = np.array([d.timetuple().tm_yday for d in days])
    x = 8 - 10 * np.cos(2 * np.pi * (doy - 15) / 365.25) + 3 * np.sin(4 * np.pi * doy / 365.25)
    cov = add_anomalies(pl.DataFrame({"date": days, "T7": x, "T30": x, "P30": x + 50}),
                        period=(days[0], days[-1]))
    assert np.abs(cov["dT7"].to_numpy()).max() < 0.05
    with pytest.raises(ValueError):
        add_anomalies(cov, period=(date(2030, 1, 1), date(2031, 1, 1)))


def test_s1_b2p_beats_sinusoid_when_weather_anomalies_drive_signal():
    days = [date(2014, 1, 1) + timedelta(days=i) for i in range(365 * 12)]
    rng = np.random.default_rng(3)
    # Slow, year-specific temperature anomaly (smoothed noise, ~2-3 °C).
    anom = np.convolve(rng.normal(0, 1, len(days)), np.ones(60) / 60 * 8, mode="same")
    daily, dd = _weather(days, anomaly=anom)
    cov = weather_covariates(daily, dd, clim_period=(date(2014, 1, 1), date(2020, 12, 31)))
    acq = _calendar()
    dT30 = pl.DataFrame({"date": acq}).join(cov, on="date", how="left")["dT30"].to_numpy()
    t = years_since_t0(acq)
    # Lagged seasonal cycle (a sinusoid can absorb it) + response to this year's anomaly.
    base = 1.0 * t + 2.0 * np.cos(2 * np.pi * (t - 0.6))
    Y = np.stack([base + 0.8 * dT30 + rng.normal(0, 0.5, len(t)) for _ in range(30)])
    sc = s1_scores(ProductMatrix("p", np.array([str(i) for i in range(30)]), acq, Y), cov)
    assert (sc["mae_B2p"] < sc["mae_B1"]).mean() > 0.9
    assert sc["mae_B2p"].median() < 0.8
