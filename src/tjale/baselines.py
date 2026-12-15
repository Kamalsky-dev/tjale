"""Seasonal baselines per point (PREREGISTRATION.md, "Baselines" and S1).

* B0: a + v t
* B1: a + v t + c cos 2πt + s sin 2πt
* B2: a + v t + β1 T7 + β2 √ADDF + β3 P30   (weather from SMHI, averaged over stations)
* B2′ ("B2p", amendment A2): B1 + β1 ΔT7 + β2 ΔT30 + β3 ΔP30, where ΔX is the departure from
  a 2010–2020 daily climatology (mean + 3 annual harmonics), so only this year's weather
  can add information beyond the average cycle.

All points of one EGMS product share an acquisition calendar, so a product is fitted as a
matrix: Y (points × dates) with a missing-value mask, solved point by point through batched
normal equations. This is exact OLS for each point and fast enough for ~10^5 points.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import polars as pl

T0 = date(2021, 1, 1)
MODELS = ("B0", "B1", "B2", "B2p")
COVARIATES = ("T7", "F", "P30")
ANOMALIES = ("dT7", "dT30", "dP30")
CLIM_PERIOD = (date(2010, 1, 1), date(2020, 12, 31))
CLIM_HARMONICS = 3


# --------------------------------------------------------------------------- covariates


def weather_covariates(
    daily: pl.DataFrame,
    degree_days: pl.DataFrame,
    clim_period: tuple[date, date] = CLIM_PERIOD,
) -> pl.DataFrame:
    """Daily T7, F (=√ADDF) and P30, each averaged over the stations that report that day.

    ``daily``: SMHI long table (variable, date, value, station_id).
    ``degree_days``: output of ``tjale.meteo.degree_days`` (station_id, date, sqrt_addf).
    Rolling windows are computed per station on a complete daily calendar, so a missing day
    shortens the window (min_samples) rather than shifting it.
    """

    def per_station(var: str, window: int, how: str, name: str, min_samples: int) -> pl.DataFrame:
        part = daily.filter(pl.col("variable") == var).select("station_id", "date", "value")
        out = []
        for (sid,), g in part.group_by(["station_id"], maintain_order=True):
            cal = pl.DataFrame({"date": pl.date_range(g["date"].min(), g["date"].max(), "1d",
                                                      eager=True)})
            g = cal.join(g.select("date", "value"), on="date", how="left").sort("date")
            col = pl.col("value")
            roll = (col.rolling_mean(window, min_samples=min_samples) if how == "mean"
                    else col.rolling_sum(window, min_samples=min_samples))
            out.append(g.select("date", roll.alias(name)).with_columns(pl.lit(sid).alias("sid")))
        return pl.concat(out).group_by("date").agg(pl.col(name).mean())

    t7 = per_station("t_mean_c", 7, "mean", "T7", min_samples=4)
    t30 = per_station("t_mean_c", 30, "mean", "T30", min_samples=15)
    p30 = per_station("precip_mm", 30, "sum", "P30", min_samples=30)
    f = (
        degree_days.filter(pl.col("t_mean_c").is_not_null())
        .group_by("date")
        .agg(pl.col("sqrt_addf").mean().alias("F"))
    )
    out = t7
    for part in (t30, f, p30):
        out = out.join(part, on="date", how="full", coalesce=True)
    return add_anomalies(out.sort("date"), clim_period)


def _harmonics(dates, n: int = CLIM_HARMONICS) -> np.ndarray:
    doy = np.array([d.timetuple().tm_yday for d in dates], dtype=float)
    w = 2 * np.pi * doy / 365.25
    cols = [np.ones_like(w)]
    for k in range(1, n + 1):
        cols += [np.cos(k * w), np.sin(k * w)]
    return np.column_stack(cols)


def add_anomalies(cov: pl.DataFrame, period: tuple[date, date] = CLIM_PERIOD) -> pl.DataFrame:
    """Add ΔT7, ΔT30, ΔP30: departures from a day-of-year climatology fitted on ``period``.

    The climatology is a least-squares mean plus ``CLIM_HARMONICS`` annual harmonics, fitted
    to the station-averaged daily series inside ``period`` only (amendment A2).
    """
    dates = cov["date"].to_list()
    H = _harmonics(dates)
    in_period = np.array([period[0] <= d <= period[1] for d in dates])
    new = {}
    for src, dst in zip(("T7", "T30", "P30"), ANOMALIES, strict=True):
        if src not in cov.columns:
            continue
        x = cov[src].to_numpy().astype(float)
        ok = in_period & ~np.isnan(x)
        if ok.sum() < 300:
            raise ValueError(f"climatology for {src}: only {ok.sum()} days in {period}")
        coef, *_ = np.linalg.lstsq(H[ok], x[ok], rcond=None)
        new[dst] = x - H @ coef
    return cov.with_columns([pl.Series(k, v) for k, v in new.items()])


def years_since_t0(dates) -> np.ndarray:
    return np.array([(d - T0).days / 365.25 for d in dates])


def design(model: str, t: np.ndarray, cov: np.ndarray | None = None) -> np.ndarray:
    """Design matrix (dates × params). ``cov`` is (dates × 3) standardised T7, F, P30."""
    cols = [np.ones_like(t), t]
    if model == "B1":
        cols += [np.cos(2 * np.pi * t), np.sin(2 * np.pi * t)]
    elif model in ("B2", "B2p"):
        if cov is None:
            raise ValueError(f"{model} needs covariates")
        if model == "B2p":
            cols += [np.cos(2 * np.pi * t), np.sin(2 * np.pi * t)]
        cols += [cov[:, k] for k in range(cov.shape[1])]
    elif model != "B0":
        raise ValueError(f"unknown model {model}")
    return np.column_stack(cols)


# --------------------------------------------------------------------------- fitting


def fit_masked(X: np.ndarray, Y: np.ndarray, M: np.ndarray, ridge: float = 1e-9) -> np.ndarray:
    """Per-point OLS. X: (d, k), Y: (p, d) with NaN where missing, M: (p, d) bool observed.

    Returns coefficients (p, k); NaN rows where a point has fewer observations than params.
    """
    W = M.astype(float)
    Yz = np.where(M, Y, 0.0)
    XtX = np.einsum("pd,di,dj->pij", W, X, X)
    XtY = np.einsum("pd,di->pi", Yz, X)
    k = X.shape[1]
    XtX += ridge * np.eye(k)
    beta = np.linalg.solve(XtX, XtY[..., None])[..., 0]
    beta[W.sum(axis=1) < k + 1] = np.nan
    return beta


@dataclass
class ProductMatrix:
    product_id: str
    pids: np.ndarray
    dates: list[date]
    Y: np.ndarray  # (points, dates), NaN missing


def to_matrix(
    series: pl.DataFrame, product_id: str, pids: list[str] | None = None
) -> ProductMatrix:
    s = series.filter(pl.col("product_id") == product_id)
    if pids is not None:
        s = s.filter(pl.col("pid").is_in(pids))
    wide = s.pivot(on="date", index="pid", values="disp_mm", sort_columns=True)
    date_cols = [c for c in wide.columns if c != "pid"]
    dates = [date.fromisoformat(str(c)[:10]) for c in date_cols]
    order = np.argsort(dates)
    Y = wide.select(date_cols).to_numpy().astype(float)[:, order]
    return ProductMatrix(product_id, wide["pid"].to_numpy(), [dates[i] for i in order], Y)


def covariate_matrix(
    cov: pl.DataFrame, dates: list[date], columns: tuple[str, ...] = COVARIATES
) -> np.ndarray:
    tab = pl.DataFrame({"date": dates}).join(cov, on="date", how="left")
    arr = tab.select(list(columns)).to_numpy().astype(float)
    if np.isnan(arr).any():
        bad = [str(d) for d, row in zip(dates, arr, strict=True) if np.isnan(row).any()]
        raise ValueError(f"missing weather covariates on {len(bad)} dates, e.g. {bad[:3]}")
    return arr


def standardised_covariates(
    cov: pl.DataFrame, dates: list[date], train: np.ndarray, columns: tuple[str, ...]
) -> np.ndarray:
    """Covariates on ``dates``, standardised with the training-period mean and SD."""
    C = covariate_matrix(cov, dates, columns)
    mu, sd = C[train].mean(axis=0), C[train].std(axis=0)
    return (C - mu) / np.where(sd > 0, sd, 1.0)


MODEL_COVARIATES = {"B2": COVARIATES, "B2p": ANOMALIES}


def residuals(pm: ProductMatrix, cov: pl.DataFrame | None, model: str, split: date) -> np.ndarray:
    """Observed minus fitted (points × dates), the model fitted on dates before ``split``."""
    t = years_since_t0(pm.dates)
    train = np.array([d < split for d in pm.dates])
    C = None
    if model in MODEL_COVARIATES:
        if cov is None:
            raise ValueError(f"{model} needs weather covariates")
        C = standardised_covariates(cov, pm.dates, train, MODEL_COVARIATES[model])
    X = design(model, t, C)
    M = ~np.isnan(pm.Y)
    beta = fit_masked(X, pm.Y, M & train[None, :])
    return pm.Y - beta @ X.T


# --------------------------------------------------------------------------- S1


def s1_scores(
    pm: ProductMatrix, cov: pl.DataFrame, split: date = date(2025, 1, 1)
) -> pl.DataFrame:
    """Held-out MAE per point and model (PREREGISTRATION.md, S1 with amendments A1, A2).

    Fit on dates before ``split``; predict dates from ``split`` on and compare directly
    with the observations (no re-referencing; the fitted intercept sets the level).
    """
    t = years_since_t0(pm.dates)
    train = np.array([d < split for d in pm.dates])
    test = ~train
    if train.sum() < 10 or test.sum() < 3:
        raise ValueError(f"{pm.product_id}: not enough train/test dates")
    covs = {m: standardised_covariates(cov, pm.dates, train, cols)
            for m, cols in MODEL_COVARIATES.items()}

    M = ~np.isnan(pm.Y)
    out = {"pid": pm.pids, "product_id": [pm.product_id] * len(pm.pids),
           "n_train": (M & train).sum(axis=1), "n_test": (M & test).sum(axis=1)}
    for model in MODELS:
        X = design(model, t, covs.get(model))
        beta = fit_masked(X, pm.Y, M & train[None, :])
        fitted = beta @ X.T  # (p, d)
        err = np.where(M & test[None, :], np.abs(fitted - pm.Y), np.nan)
        with np.errstate(invalid="ignore"):
            out[f"mae_{model}"] = np.nanmean(err, axis=1)
            resid = np.where(M & train[None, :], pm.Y - fitted, np.nan)
            out[f"train_rmse_{model}"] = np.sqrt(np.nanmean(resid**2, axis=1))
        out[f"v_{model}"] = beta[:, 1]
    return pl.DataFrame(out)


# --------------------------------------------------------------------------- blocks


def block_bootstrap_mean(
    values: np.ndarray, blocks: np.ndarray, n_boot: int = 2000, seed: int = 0
) -> dict[str, float]:
    """Mean over blocks of the block means, with a percentile 95% CI from resampled blocks."""
    ok = ~np.isnan(values)
    vals, blk = values[ok], blocks[ok]
    uniq, inv = np.unique(blk, return_inverse=True)
    block_mean = np.bincount(inv, weights=vals) / np.bincount(inv)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    boot = block_mean[draws].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"estimate": float(block_mean.mean()), "ci_low": float(lo), "ci_high": float(hi),
            "n_blocks": int(len(uniq)), "n_points": int(ok.sum())}


def decide(res: dict[str, float], negligible_mm: float = 0.1) -> str:
    """PREREGISTRATION.md S1 decision rule for a difference (first model − second model)."""
    if abs(res["estimate"]) < negligible_mm:
        return "negligible"
    if res["ci_low"] > 0:
        return "second model better"
    if res["ci_high"] < 0:
        return "first model better"
    return "no detectable difference"
