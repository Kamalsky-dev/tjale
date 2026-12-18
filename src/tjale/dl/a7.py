"""A7: robustness checks for D5 (PREREGISTRATION.md, amendment A7).

1. Time-forward holdout: D5-TF is trained only on data before 2024 (baseline before 2023,
   monitoring 2023) and scores the unchanged A4 benchmark (monitoring 2024-25).
2. Change shapes D5 was not trained on (step, settlement, seasonal heave), compared with
   D2 at a matched false-alarm budget.
3. D5 under the 2-of-n confirmation rule (descriptive).
4. Training-seed variability (descriptive).

D1/D2 are scored here on the same ``SeriesSet`` as D5, so all detectors see identical
series, t0 and injections. D2's A6 figure is reproduced as a check.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, fields
from datetime import date

import numpy as np

from tjale import detect as dt
from tjale.dl import d5

TF_SPLIT = date(2023, 1, 1)
TF_END = date(2024, 1, 1)
BUDGET = 10.0  # false-alarmed segment-tracks per 100 track-km-yr
SETTLE_TAU = 0.25  # years
SEASON_PEAK_DAY = int(np.datetime64("2021-02-14", "D").astype(np.int64))
SHAPES: dict[str, tuple[float, ...]] = {
    "ramp": dt.DV,
    "step": (5.0, 10.0, 20.0),
    "settlement": (5.0, 10.0, 20.0),
    "seasonal": (2.5, 5.0, 10.0),
}
PRIMARY = {"ramp": dt.DV_PRIMARY, "step": 10.0, "settlement": 10.0, "seasonal": 5.0}
HELD_OUT = ("step", "settlement", "seasonal")
DEFAULT_CFG = d5.TrainConfig()
SEEDS = (0, 1, 2)  # seed r trains fold k with seed k + 1000·r; r = 0 is A6


# --------------------------------------------------------------------------- injections


@dataclass(frozen=True)
class Inj:
    shape: str
    size: float
    unit_t0: bool = False  # use the common t0 of the 2-of-n unit instead of the A4 t0

    @property
    def name(self) -> str:
        return f"{self.shape}_{self.size:g}" + ("_unit" if self.unit_t0 else "")


def all_injections() -> list[Inj]:
    return [Inj(sh, sz) for sh, sizes in SHAPES.items() for sz in sizes]


def displacement(shape: str, size: float, tyear: np.ndarray, day: np.ndarray,
                 t0_step: np.ndarray) -> np.ndarray:
    """LOS displacement (mm, positive towards the satellite) per series and step."""
    n, T = tyear.shape
    rows = np.arange(n)
    tau = np.clip(tyear - tyear[rows, t0_step][:, None], 0.0, None)
    after = np.arange(T)[None, :] >= t0_step[:, None]
    if shape == "ramp":  # as A4: +Δv·τ
        return size * tau
    if shape == "step":
        return np.where(after, -size, 0.0)
    if shape == "settlement":
        return -size * (1.0 - np.exp(-tau / SETTLE_TAU))
    if shape == "seasonal":
        phase = 2.0 * np.pi * (day - SEASON_PEAK_DAY) / 365.25
        return size * np.minimum(tau, 1.0) * np.cos(phase)
    raise ValueError(shape)


# --------------------------------------------------------------------------- series sets


def subset(s: d5.SeriesSet, keep: np.ndarray) -> d5.SeriesSet:
    return d5.SeriesSet(**{f.name: getattr(s, f.name)[keep] for f in fields(s)})


@contextmanager
def split_at(d: date) -> Iterator[None]:
    """Temporarily move the baseline/monitoring split (``detect.SPLIT``)."""
    old = dt.SPLIT
    dt.SPLIT = d
    try:
        yield
    finally:
        dt.SPLIT = old


def truncate(s: d5.SeriesSet, end: date = TF_END, min_obs: int = 3) -> d5.SeriesSet:
    """Remove every acquisition from ``end`` on; keep series with ≥ min_obs monitoring obs."""
    late = s.day >= np.datetime64(end, "D").astype(np.int64)
    z = s.z.copy()
    z[late] = np.nan
    mon = s.mon & ~late
    s2 = d5.SeriesSet(**{f.name: getattr(s, f.name) for f in fields(s)})
    s2.z, s2.mon = z, mon
    return subset(s2, (np.isfinite(z) & mon).sum(axis=1) >= min_obs)


def segment_blocks(s: d5.SeriesSet) -> dict[str, str]:
    """5 km block per segment from the mean centre of its series (as ``fold_of_segments``)."""
    xs: dict[str, list[float]] = {}
    ys: dict[str, list[float]] = {}
    for g, x, y in zip(s.segment, s.x, s.y, strict=True):
        xs.setdefault(g, []).append(x)
        ys.setdefault(g, []).append(y)
    return {g: f"{int(np.mean(xs[g]) // dt.BLOCK_M)}_{int(np.mean(ys[g]) // dt.BLOCK_M)}"
            for g in xs}


def train_folds(s_train: d5.SeriesSet, s_test: d5.SeriesSet, folds: int) -> np.ndarray:
    """Fold of each training series under the test set's fold assignment; −1 = no test fold
    (used for training in every fold)."""
    test_fold = d5.fold_of_segments(s_test, folds)
    seg_fold = dict(zip(s_test.segment, test_fold, strict=True))
    tb = segment_blocks(s_test)
    block_fold = {tb[g]: f for g, f in seg_fold.items()}
    trb = segment_blocks(s_train)
    return np.array([seg_fold.get(g, block_fold.get(trb[g], -1)) for g in s_train.segment])


# --------------------------------------------------------------------------- 2-of-n units


@dataclass
class Units:
    members: list[np.ndarray]  # series indices per unit
    keys: np.ndarray
    block: np.ndarray
    exposure_km_yr: np.ndarray  # per unit: 100 m × mean monitoring years of members
    t0_step: np.ndarray  # per series (A4 t0 for series in no unit)


def direction_of(keys: np.ndarray) -> np.ndarray:
    return np.array([k.split("|", 1)[0].removeprefix("explorer_")[0] for k in keys])


def units(s: d5.SeriesSet, seed: int = 0) -> Units:
    """(segment, orbit direction) with ≥ 2 series; one common t0 date per unit, drawn among
    the members' monitoring dates that leave ≥ 180 days on every member (as in H3′)."""
    direc = direction_of(s.keys)
    groups: dict[tuple[str, str], list[int]] = {}
    for i, (g, dr) in enumerate(zip(s.segment, direc, strict=True)):
        groups.setdefault((g, dr), []).append(i)
    rng = np.random.default_rng(seed)
    t0 = s.t0_step.copy()
    members, keys, block, exp = [], [], [], []
    for (g, dr), idx in sorted(groups.items()):
        if len(idx) < 2:
            continue
        mon_days = [s.day[i][s.mon[i] & (s.day[i] > 0)] for i in idx]
        last = min(int(m[-1]) for m in mon_days)
        cand = sorted({int(d) for m in mon_days for d in m if last - d >= dt.MIN_TAIL_DAYS})
        if not cand:
            continue
        t0_day = cand[int(rng.integers(len(cand)))]
        for i in idx:
            row = np.where(s.day[i] > 0, s.day[i], np.iinfo(np.int64).max)
            t0[i] = int(np.searchsorted(row, t0_day))
        members.append(np.array(idx))
        keys.append(f"{g}|{dr}")
        block.append(s.block[idx[0]])
        exp.append(float(np.mean(s.exposure_km_yr[idx])))
    return Units(members, np.array(keys), np.array(block), np.array(exp), t0)


def unit_arrays(u: Units, clean: np.ndarray, det: np.ndarray, k: int
                ) -> tuple[np.ndarray, np.ndarray]:
    """Unit alarm/detection flags (units × H): at least k member series alarm/detect."""
    a = np.stack([clean[m].sum(axis=0) >= k for m in u.members])
    d = np.stack([det[m].sum(axis=0) >= k for m in u.members])
    return a, d


# --------------------------------------------------------------------------- scoring


Scores = dict[str, np.ndarray]


def _delay(first_day: np.ndarray, t0_day: np.ndarray) -> np.ndarray:
    return np.where(first_day >= 0, first_day - t0_day[:, None], np.nan).astype(np.float32)


def classic_scores(detector: str, s: d5.SeriesSet, rows: np.ndarray, injs: list[Inj],
                   unit_t0: np.ndarray | None = None) -> Scores:
    """D1/D2 on the monitoring part of the D5 series (same σ, t0 and validity as A4)."""
    kind = "z2" if detector == "D1" else "cusum"
    h = dt.H_GRID[detector]
    z = np.where(s.mon[rows], s.z[rows], np.nan).astype(np.float64)
    a, _ = dt.run_detector(kind, z, h)
    out: Scores = {"clean": a > 0}
    day = s.day[rows]
    for inj in injs:
        t0 = (unit_t0 if inj.unit_t0 else s.t0_step)[rows]
        disp = displacement(inj.shape, inj.size, s.tyear[rows], day, t0)
        _, first = dt.run_detector(kind, z + disp / s.sigma[rows, None], h, t0_idx=t0)
        out[inj.name] = first >= 0
        if inj.size == PRIMARY[inj.shape]:
            fd = np.where(first >= 0, np.take_along_axis(day, np.clip(first, 0, None), 1), -1)
            out["delay:" + inj.name] = _delay(fd, day[np.arange(len(rows)), t0])
    return out


def d5_scores(model, s: d5.SeriesSet, rows: np.ndarray, injs: list[Inj], device: str,
              unit_t0: np.ndarray | None = None) -> Scores:
    """D5 alarm flags on ``d5.H_GRID`` (probability ≥ h at a monitoring acquisition)."""
    h = d5.H_GRID
    z, st = s.z[rows], s.static[rows]
    obs_mon = np.isfinite(z) & s.mon[rows]
    p = d5.predict(model, z, st, device)
    out: Scores = {"clean": np.where(obs_mon, p, 0.0).max(axis=1)[:, None] >= h[None, :]}
    day = s.day[rows]
    steps = np.arange(z.shape[1])[None, :]
    for inj in injs:
        t0 = (unit_t0 if inj.unit_t0 else s.t0_step)[rows]
        disp = displacement(inj.shape, inj.size, s.tyear[rows], day, t0)
        pi = d5.predict(model, z + disp / s.sigma[rows, None], st, device)
        pi = np.where(obs_mon & (steps >= t0[:, None]), pi, 0.0)
        run = np.maximum.accumulate(pi, axis=1)
        out[inj.name] = run[:, -1][:, None] >= h[None, :]
        if inj.size == PRIMARY[inj.shape]:
            fd = np.full((len(rows), len(h)), -1, dtype=np.int64)
            for i in range(len(rows)):
                idx = np.searchsorted(run[i], h, side="left")
                ok = idx < run.shape[1]
                fd[i, ok] = day[i, idx[ok]]
            out["delay:" + inj.name] = _delay(fd, day[np.arange(len(rows)), t0])
    return out


def cross_validated(s_test: d5.SeriesSet, injs: list[Inj], device: str, seed_round: int = 0,
                    s_train: d5.SeriesSet | None = None, unit_t0: np.ndarray | None = None,
                    cfg: d5.TrainConfig = DEFAULT_CFG, log: Callable = print
                    ) -> tuple[Scores, list[dict]]:
    """Out-of-fold D5 scores. ``s_train`` (default: ``s_test``) supplies training series;
    fold k trains on series outside the test set's fold k with seed k + 1000·seed_round."""
    folds_test = d5.fold_of_segments(s_test, cfg.folds)
    s_train = s_test if s_train is None else s_train
    folds_train = folds_test if s_train is s_test else train_folds(s_train, s_test, cfg.folds)
    out: Scores = {}
    logs = []
    for k in range(cfg.folds):
        test = np.flatnonzero(folds_test == k)
        train = np.flatnonzero(folds_train != k)
        t_start = time.time()
        model, hist = d5.train_model(s_train, train, cfg, seed=k + 1000 * seed_round,
                                     device=device)
        part = d5_scores(model, s_test, test, injs, device, unit_t0)
        for key, v in part.items():
            if key not in out:
                out[key] = np.zeros((len(s_test),) + v.shape[1:], dtype=v.dtype)
            out[key][test] = v
        logs.append({"fold": k, "train_series": len(train), "test_series": len(test),
                     "last_epoch_loss": hist[-1], "seconds": time.time() - t_start})
        log(f"  fold {k}: {len(train)} train / {len(test)} test, loss {hist[-1]:.3f}, "
            f"{time.time() - t_start:.0f} s")
    return out, logs


# --------------------------------------------------------------------------- evaluation


def pooled(s: d5.SeriesSet, sc: Scores, shape: str = "ramp") -> dt.Pooled:
    """A4-style Pooled for one shape (sizes mapped onto ``dt.DV`` slots for the ramp)."""
    det = {sz: sc[f"{shape}_{sz:g}"] for sz in SHAPES[shape]}
    delay = sc.get(f"delay:{shape}_{PRIMARY[shape]:g}")
    return dt.Pooled(s.keys, s.block, s.exposure_km_yr, sc["clean"].astype(np.int32), det,
                     delay.astype(float) if delay is not None else None)


def block_weights(block: np.ndarray, n_boot: int = 2000, seed: int = 0
                  ) -> tuple[np.ndarray, np.ndarray]:
    """(W n_boot × n_blocks of block resample counts, block index per row)."""
    blocks, inv = np.unique(block, return_inverse=True)
    draws = np.random.default_rng(seed).integers(0, len(blocks), size=(n_boot, len(blocks)))
    W = np.stack([np.bincount(d, minlength=len(blocks)) for d in draws]).astype(float)
    return W, inv


def _bsum(inv: np.ndarray, nb: int, v: np.ndarray) -> np.ndarray:
    out = np.zeros((nb,) + v.shape[1:])
    np.add.at(out, inv, v)
    return out


def recall_at_budget(W: np.ndarray, inv: np.ndarray, clean: np.ndarray, det: np.ndarray,
                     exposure: np.ndarray, budget: float = BUDGET) -> np.ndarray:
    """Recall at the most sensitive threshold with FA ≤ budget, per row of W (NaN if none).

    Thresholds must be ascending (FA non-increasing along the grid)."""
    nb = W.shape[1]
    A, D = _bsum(inv, nb, clean.astype(float)), _bsum(inv, nb, det.astype(float))
    E, N = _bsum(inv, nb, exposure), _bsum(inv, nb, np.ones(len(inv)))
    fa = (W @ A) / (W @ E)[:, None] * 100
    ok = fa <= budget + 1e-12
    idx = np.argmax(ok, axis=1)
    rec = (W @ D) / (W @ N)[:, None]
    return np.where(ok.any(axis=1), rec[np.arange(len(W)), idx], np.nan)


def budget_index(clean: np.ndarray, exposure: np.ndarray, budget: float = BUDGET) -> int:
    fa = clean.sum(axis=0) / exposure.sum() * 100
    ok = fa <= budget + 1e-12
    return int(np.argmax(ok)) if ok.any() else -1


def paired_recall(s: d5.SeriesSet, a: Scores, b: Scores, name: str, budget: float = BUDGET,
                  n_boot: int = 2000, seed: int = 0) -> dict[str, float]:
    """recall(b) − recall(a) at a matched FA budget, paired 5 km block bootstrap."""
    W, inv = block_weights(s.block, n_boot, seed)
    one = np.ones((1, W.shape[1]))
    ra = recall_at_budget(one, inv, a["clean"], a[name], s.exposure_km_yr, budget)[0]
    rb = recall_at_budget(one, inv, b["clean"], b[name], s.exposure_km_yr, budget)[0]
    d = (recall_at_budget(W, inv, b["clean"], b[name], s.exposure_km_yr, budget)
         - recall_at_budget(W, inv, a["clean"], a[name], s.exposure_km_yr, budget))
    lo, hi = np.nanpercentile(d, [2.5, 97.5])
    return {"recall_a": float(ra), "recall_b": float(rb), "estimate": float(rb - ra),
            "ci_low": float(lo), "ci_high": float(hi), "n_failed": int(np.isnan(d).sum())}


def verdict(rows: list[dict], better: str, worse: str, otherwise: str) -> str:
    if all(r["ci_low"] > 0 for r in rows):
        return better
    if all(r["ci_high"] < 0 for r in rows):
        return worse
    return otherwise


def unit_op(u: Units, sc: Scores, k: int, target: float = dt.RECALL) -> dict[str, float]:
    """Unit false alarms per 100 corridor-km-yr at recall ``target`` (ramp Δv = 10, unit t0)."""
    a, d = unit_arrays(u, sc["clean"], sc[Inj("ramp", dt.DV_PRIMARY, True).name], k)
    recall = d.mean(axis=0)
    i = int(dt.pick_h(recall[None, :], target)[0])
    if i < 0:
        return {"recall": float(recall.max()), "fa_100km_yr": np.nan}
    return {"recall": float(recall[i]),
            "fa_100km_yr": float(a[:, i].sum() / u.exposure_km_yr.sum() * 100)}
