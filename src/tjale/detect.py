"""Detection benchmark on presumed-stable corridor segments (PREREGISTRATION.md, A4).

Pipeline per region:

1. Presumed-stable points (EGMS attributes only) are assigned to 100 m segments.
2. Per EGMS track, baselines are fitted per point on acquisitions before 2024 and the
   residuals are reduced to one series per segment-track (median over its points).
3. Detectors run on the 2024+ monitoring part of each series:
   D1 two consecutive robust-z exceedances, D2 two-sided CUSUM, D4 = D2 on the series
   minus the median of segment-tracks 300-1500 m away (removes common-mode signal).
4. Each series is scored clean (false alarms) and with a synthetic LOS velocity change
   Δv·(t − t0) added from a random t0 (recall). Because baselines are fitted before
   2024 only, an injection adds exactly that ramp to the residuals.
5. Thresholds are set per baseline × detector so that recall = 0.8 at Δv = 10 mm/yr;
   the false-alarm rate per 100 km-yr is compared with a paired 5 km block bootstrap.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import polars as pl

SPLIT = date(2024, 1, 1)
DV = (5.0, 10.0, 20.0, 40.0)
DV_PRIMARY = 10.0
RECALL = 0.8
K = 0.5
MIN_POINTS = 3
MIN_TAIL_DAYS = 180
NEIGH_M = (300.0, 1500.0)
MIN_NEIGH = 3
BLOCK_M = 5000.0
SEG_KM = 0.1
MODELS = ("B1", "B2", "B2p")
DETECTORS = ("D1", "D2", "D4")
# Threshold grids. The first real run used CUSUM grids ending at h = 30; recall at
# Δv = 10 mm/yr was still above 0.8 there, so the A4 operating point lay beyond the grid.
# The grids were widened (implementation only; the A4 rule is unchanged).
H_GRID = {
    "D1": np.round(np.arange(1.0, 15.0001, 0.05), 3),
    "D2": np.round(np.geomspace(0.5, 1000.0, 500), 3),
    "D4": np.round(np.geomspace(0.5, 1000.0, 500), 3),
}


# --------------------------------------------------------------------------- population


def presumed_stable(points: pl.DataFrame, exclude_xy_r: tuple[float, float, float] | None = None
                    ) -> pl.DataFrame:
    """A4 'presumed stable' filter. ``points`` needs x, y (metric), product_id, EGMS attrs."""
    p = points.with_columns(
        ((pl.col("x") // BLOCK_M).cast(pl.Int64).cast(pl.Utf8) + "_"
         + (pl.col("y") // BLOCK_M).cast(pl.Int64).cast(pl.Utf8)).alias("block")
    ).with_columns(
        pl.col("mean_velocity").median().over(["product_id", "block"]).alias("v_block")
    )
    keep = (
        (pl.col("temporal_coherence") >= 0.7)
        & ((pl.col("mean_velocity") - pl.col("v_block")).abs() <= 2.0)
        & (pl.col("acceleration").abs() <= 2.0)
    )
    if exclude_xy_r is not None:
        x0, y0, r = exclude_xy_r
        keep = keep & (((pl.col("x") - x0) ** 2 + (pl.col("y") - y0) ** 2) > r**2)
    return p.filter(keep)


# --------------------------------------------------------------------------- series


@dataclass
class SegTrack:
    """All qualifying segment-tracks of one EGMS product."""

    product_id: str
    keys: list[str]
    x: np.ndarray
    y: np.ndarray
    dates: list[date]
    t0_idx: np.ndarray  # index into the monitoring dates
    R: dict[str, np.ndarray] = field(default_factory=dict)  # model -> (n_seg, n_dates)
    kinds: list[str] = field(default_factory=list)  # "road" / "rail" per segment-track

    @property
    def direction(self) -> str:
        """Orbit direction, "A" or "D", from the EGMS track name in the product id."""
        name = self.product_id.removeprefix("explorer_")
        return name[0]

    @property
    def mon(self) -> np.ndarray:
        return np.array([d >= SPLIT for d in self.dates])

    @property
    def years(self) -> np.ndarray:
        from tjale.baselines import years_since_t0

        return years_since_t0(self.dates)

    @property
    def monitoring_years(self) -> float:
        mon_dates = [d for d in self.dates if d >= SPLIT]
        return (mon_dates[-1] - SPLIT).days / 365.25 if mon_dates else 0.0


def group_rows(seg: np.ndarray, min_points: int = MIN_POINTS) -> dict[str, np.ndarray]:
    """Row indices per segment key, for segments with at least ``min_points`` rows."""
    order = np.argsort(seg, kind="stable")
    uniq, start, counts = np.unique(seg[order], return_index=True, return_counts=True)
    return {u: order[s0:s0 + c] for u, s0, c in zip(uniq, start, counts, strict=True)
            if c >= min_points}


def median_series(resid: np.ndarray, groups: dict[str, np.ndarray], keys: list[str]
                  ) -> np.ndarray:
    """Median over each segment's points per date; NaN where fewer than 2 points report."""
    out = np.full((len(keys), resid.shape[1]), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for i, k in enumerate(keys):
            block = resid[groups[k]]
            med = np.nanmedian(block, axis=0)
            med[(~np.isnan(block)).sum(axis=0) < 2] = np.nan
            out[i] = med
    return out


def draw_t0(dates: list[date], n: int, rng: np.random.Generator) -> np.ndarray:
    """t0 index (into monitoring dates) uniform among those leaving ≥ 180 days after them."""
    mon = [d for d in dates if d >= SPLIT]
    ok = [i for i, d in enumerate(mon) if (mon[-1] - d).days >= MIN_TAIL_DAYS]
    if not ok:
        return np.full(n, -1)
    return rng.choice(ok, size=n)


def neighbour_difference(R: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """D4 input: each series minus the median series of segment-tracks 300–1500 m away."""
    d = np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :])
    near = (d >= NEIGH_M[0]) & (d <= NEIGH_M[1])
    out = np.full_like(R, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for i in range(len(R)):
            if near[i].sum() >= MIN_NEIGH:
                out[i] = R[i] - np.nanmedian(R[near[i]], axis=0)
    return out


def robust_sigma(R_train: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(R_train, axis=1, keepdims=True)
        s = 1.4826 * np.nanmedian(np.abs(R_train - med), axis=1)
    s[~(s > 0)] = np.nan
    return s


# --------------------------------------------------------------------------- detectors


def run_detector(kind: str, z: np.ndarray, h: np.ndarray, t0_idx: np.ndarray | None = None,
                 k: float = K) -> tuple[np.ndarray, np.ndarray]:
    """Run D1 ('z2') or CUSUM ('cusum') on z (n × T, NaN = no acquisition) for thresholds h.

    Returns (alarm counts n × H, index of first alarm at or after t0 n × H, −1 if none).
    State resets after every alarm. Missing acquisitions are skipped, not zero-filled.
    """
    n, T = z.shape
    hh = h[None, :]
    alarms = np.zeros((n, len(h)), dtype=np.int32)
    first = np.full((n, len(h)), -1, dtype=np.int32)
    a = np.zeros((n, len(h)))
    b = np.zeros((n, len(h)))
    for t in range(T):
        ok = ~np.isnan(z[:, t])
        if not ok.any():
            continue
        zc = np.where(ok, z[:, t], 0.0)[:, None]
        okc = ok[:, None]
        if kind == "cusum":
            a = np.where(okc, np.maximum(0.0, a + zc - k), a)
            b = np.where(okc, np.maximum(0.0, b - zc - k), b)
            alarm = okc & ((a >= hh) | (b >= hh))
            a[alarm] = 0.0
            b[alarm] = 0.0
        elif kind == "z2":
            cur = np.where(np.abs(zc) >= hh, np.sign(zc), 0.0)
            alarm = okc & (cur != 0) & (cur == a)
            a = np.where(okc, np.where(alarm, 0.0, cur), a)
        else:
            raise ValueError(kind)
        alarms += alarm
        if t0_idx is not None:
            newly = alarm & (first < 0) & (t >= t0_idx)[:, None]
            first[newly] = t
    return alarms, first


def scores(st: SegTrack, model: str, detector: str) -> dict[str, np.ndarray] | None:
    """Clean alarm counts and injected first-alarm indices for one product/model/detector."""
    R = st.R[model]
    if detector == "D4":
        R = neighbour_difference(R, st.x, st.y)
    mon = st.mon
    sigma = robust_sigma(R[:, ~mon])
    valid = ~np.isnan(sigma) & (st.t0_idx >= 0) & (np.isfinite(R[:, mon]).sum(axis=1) >= 3)
    if not valid.any():
        return None
    Rm = R[valid][:, mon]
    sig = sigma[valid][:, None]
    tm = st.years[mon]
    t0 = st.t0_idx[valid]
    kind = "z2" if detector == "D1" else "cusum"
    h = H_GRID[detector]
    clean, _ = run_detector(kind, Rm / sig, h)
    out = {"valid": np.flatnonzero(valid), "alarms": clean}
    ramp = np.clip(tm[None, :] - tm[t0][:, None], 0.0, None)  # years since t0
    for dv in DV:
        _, first = run_detector(kind, (Rm + dv * ramp) / sig, h, t0_idx=t0)
        out[f"first_{dv:g}"] = first
        if dv == DV_PRIMARY:
            mon_dates = np.array([d for d in st.dates if d >= SPLIT], dtype="datetime64[D]")
            delay = (mon_dates[np.clip(first, 0, None)]
                     - mon_dates[t0][:, None]).astype(float)
            out["delay_days"] = np.where(first >= 0, delay, np.nan)
    return out


# --------------------------------------------------------------------------- evaluation


def pick_h(recall: np.ndarray, target: float) -> np.ndarray:
    """Index of the largest threshold whose recall ≥ target (rows: resamples); −1 if none."""
    ok = recall >= target - 1e-12
    H = recall.shape[-1]
    idx = H - 1 - np.argmax(ok[..., ::-1], axis=-1)
    return np.where(ok.any(axis=-1), idx, -1)


@dataclass
class Pooled:
    """Per segment-track results pooled over products, for one model × detector."""

    keys: np.ndarray  # product|segment
    block: np.ndarray
    exposure_km_yr: np.ndarray
    alarms: np.ndarray  # n × H
    detected: dict[float, np.ndarray]  # dv -> n × H bool
    delay: np.ndarray  # n × H (days, NaN if missed) at DV_PRIMARY


def block_sums(p: Pooled, blocks: np.ndarray) -> dict[str, np.ndarray]:
    uniq_index = {b: i for i, b in enumerate(blocks)}
    inv = np.array([uniq_index[b] for b in p.block])
    nb = len(blocks)

    def s(v: np.ndarray) -> np.ndarray:
        out = np.zeros((nb,) + v.shape[1:])
        np.add.at(out, inv, v)
        return out

    return {"n": s(np.ones(len(inv))), "exp": s(p.exposure_km_yr), "alarms": s(p.alarms),
            "det": s(p.detected[DV_PRIMARY].astype(float))}


def operating_point(p: Pooled, h: np.ndarray, target: float) -> dict[str, float]:
    recall = p.detected[DV_PRIMARY].mean(axis=0)
    i = int(pick_h(recall[None, :], target)[0])
    if i < 0:
        return {"h": np.nan, "recall": float(recall.max()), "fa_100km_yr": np.nan}
    if i == len(h) - 1:
        raise ValueError("operating point at the top of the threshold grid; widen H_GRID")
    fa = p.alarms[:, i].sum() / p.exposure_km_yr.sum() * 100
    out = {"h": float(h[i]), "recall": float(recall[i]), "fa_100km_yr": float(fa),
           "median_delay_days": float(np.nanmedian(p.delay[:, i])), "n_series": len(p.keys),
           "km_yr": float(p.exposure_km_yr.sum())}
    for dv in DV:
        out[f"recall_dv{dv:g}"] = float(p.detected[dv][:, i].mean())
    return out


def paired_bootstrap(a: Pooled, b: Pooled, target: float, n_boot: int = 2000, seed: int = 0
                     ) -> dict[str, float]:
    """FA(a) − FA(b) at recall ``target``, thresholds recalibrated in each block resample."""
    if not np.array_equal(a.keys, b.keys):
        raise ValueError("paired bootstrap needs the same series in both arms")
    blocks = np.unique(a.block)
    sa, sb = block_sums(a, blocks), block_sums(b, blocks)
    rng = np.random.default_rng(seed)
    W = np.zeros((n_boot, len(blocks)))
    draws = rng.integers(0, len(blocks), size=(n_boot, len(blocks)))
    for r in range(n_boot):
        W[r] = np.bincount(draws[r], minlength=len(blocks))

    def fa(s: dict[str, np.ndarray]) -> np.ndarray:
        rec = (W @ s["det"]) / (W @ s["n"])[:, None]
        i = pick_h(rec, target)
        f = (W @ s["alarms"]) / (W @ s["exp"])[:, None] * 100
        return np.where(i >= 0, f[np.arange(n_boot), np.clip(i, 0, None)], np.nan)

    d = fa(sa) - fa(sb)
    lo, hi = np.nanpercentile(d, [2.5, 97.5])
    return {"ci_low": float(lo), "ci_high": float(hi), "n_blocks": len(blocks),
            "n_failed": int(np.isnan(d).sum())}


def fa_bootstrap(p: Pooled, target: float, n_boot: int = 2000, seed: int = 0
                 ) -> dict[str, float]:
    """95% CI of the false-alarm rate at recall ``target`` for one arm (block resamples)."""
    blocks = np.unique(p.block)
    s = block_sums(p, blocks)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(blocks), size=(n_boot, len(blocks)))
    W = np.stack([np.bincount(d, minlength=len(blocks)) for d in draws]).astype(float)
    rec = (W @ s["det"]) / (W @ s["n"])[:, None]
    i = pick_h(rec, target)
    f = (W @ s["alarms"]) / (W @ s["exp"])[:, None] * 100
    fa = np.where(i >= 0, f[np.arange(n_boot), np.clip(i, 0, None)], np.nan)
    lo, hi = np.nanpercentile(fa, [2.5, 97.5])
    return {"fa_ci_low": float(lo), "fa_ci_high": float(hi)}


def first_alarm_only(p: Pooled) -> Pooled:
    """Count at most one false alarm per series (A6 metric: false-alarmed segment-tracks)."""
    return Pooled(p.keys, p.block, p.exposure_km_yr, (p.alarms > 0).astype(np.int32),
                  p.detected, p.delay)


def h1_verdict(region_results: list[dict[str, float]]) -> str:
    """A4 rule over regions: CI of FA(B1) − FA(B2′) above 0 everywhere → B2′ better."""
    if all(r["ci_low"] > 0 for r in region_results):
        return "B2′ better (H1 supported)"
    if all(r["ci_high"] < 0 for r in region_results):
        return "B1 better (H1 rejected)"
    return "mixed / no difference"
