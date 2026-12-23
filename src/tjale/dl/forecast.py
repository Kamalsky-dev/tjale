"""A8: forecasting segment-track displacement within a release (PREREGISTRATION.md, H4′).

A forecast has an *origin*: a date. Every model, simple or learned, may use only
acquisitions before it. The simple models are fitted per segment-track. The learned model is
one network per region: a causal TCN reads the history up to the origin, and a small decoder
combines the simple forecasts and adds a correction for each target date. Its last layer
starts at zero, so an untrained network returns exactly the linear + seasonal forecast (B1).

2024 is the hindcast (used for every choice), 2025 is the test. Needs PyTorch.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from tjale.baselines import block_bootstrap_mean, decide, design, fit_masked, years_since_t0
from tjale.detect import BLOCK_M, robust_sigma
from tjale.dl.d5 import Block

HINDCAST = date(2024, 1, 1)
TEST = date(2025, 1, 1)
FIRST_ORIGIN = date(2022, 10, 1)
MAX_LEAD = 366  # days
LAST_K = 5  # acquisitions behind P and the B1L shift
SIGMA_MIN = 0.5  # mm
CLIP = 20.0  # sigma
SIMPLE = ("P", "B0", "B1", "B1L")
LEARNED = "TCN"
LEVEL = 0.90
LEAD_BINS = (0, 91, 181, 271, 367)  # days: 0-90, 91-180, 181-270, 271-366
MIN_BIN = 200
ROLLING_DAYS = 90
N_HIST = 7
N_TARGET = 10


@dataclass(frozen=True)
class ForecastConfig:
    """Pre-registered in A8. Only the number of epochs is chosen, on the 2024 hindcast."""

    width: int = 32
    dilations: tuple[int, ...] = (1, 2, 4, 8, 16)
    kernel: int = 3
    dropout: float = 0.1
    hidden: int = 64
    batch: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-2
    epoch_grid: tuple[int, ...] = (5, 10, 20, 40, 80)
    seeds: tuple[int, ...] = (0, 1, 2)


def _day(d: date) -> int:
    return int(np.datetime64(d, "D").astype(np.int64))


def next_january(d: date) -> date:
    return date(d.year + 1, 1, 1)


def month_starts(first: date, last: date) -> list[date]:
    out, d = [], first
    while d <= last:
        out.append(d)
        d = date(d.year + (d.month == 12), d.month % 12 + 1, 1)
    return out


def training_origins(cutoff: date) -> list[date]:
    """First of each month from FIRST_ORIGIN to one month before the cutoff."""
    return [o for o in month_starts(FIRST_ORIGIN, cutoff) if o < cutoff]


# --------------------------------------------------------------------------- data


@dataclass
class ForecastSet:
    """Segment-track displacement series of one region, left-aligned to a common length T."""

    product: np.ndarray
    segment: np.ndarray
    x: np.ndarray
    y: np.ndarray
    cal: np.ndarray  # (N,) row of the product's calendar in ``day`` / ``t``
    Y: np.ndarray  # (N, T) mm, NaN where missing or padding
    day: np.ndarray  # (C, T) days since 1970; padding is far in the future
    t: np.ndarray  # (C, T) years since 2021-01-01
    n_dates: np.ndarray  # (C,)
    products: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.segment)

    @property
    def block(self) -> np.ndarray:
        return np.array([f"{int(a // BLOCK_M)}_{int(b // BLOCK_M)}"
                         for a, b in zip(self.x, self.y, strict=True)])


PAD_DAY = 10**7


def make_set(parts: list[dict]) -> ForecastSet:
    """``parts``: one dict per product with product, segment, x, y, dates, Y (n × dates)."""
    T = max(len(p["dates"]) for p in parts)
    day = np.full((len(parts), T), PAD_DAY, dtype=np.int64)
    t = np.zeros((len(parts), T))
    Ys, cal = [], []
    for c, p in enumerate(parts):
        n = len(p["dates"])
        day[c, :n] = np.array(p["dates"], dtype="datetime64[D]").astype(np.int64)
        t[c, :n] = years_since_t0(p["dates"])
        t[c, n:] = t[c, n - 1]
        Y = np.full((len(p["segment"]), T), np.nan)
        Y[:, :n] = p["Y"]
        Ys.append(Y)
        cal.append(np.full(len(p["segment"]), c))
    cat = np.concatenate
    return ForecastSet(
        product=cat([np.full(len(p["segment"]), p["product"], dtype=object) for p in parts]),
        segment=cat([np.asarray(p["segment"], dtype=object) for p in parts]),
        x=cat([p["x"] for p in parts]), y=cat([p["y"] for p in parts]), cal=cat(cal),
        Y=cat(Ys), day=day, t=t, n_dates=np.array([len(p["dates"]) for p in parts]),
        products=[p["product"] for p in parts])


def build_set(region: str, release: str = "2020-2025", level: str = "L2B") -> ForecastSet:
    """All corridor segment-tracks with at least 3 points of coherence ≥ 0.6."""
    import polars as pl

    from tjale.baselines import to_matrix
    from tjale.detect import group_rows, median_series
    from tjale.h5 import load

    pts, series = load(release, level, region)
    pts = pts.filter(pl.col("segment_id").is_not_null())
    parts = []
    for product in sorted(pts["product_id"].unique().to_list()):
        sp = pts.filter(pl.col("product_id") == product)
        pm = to_matrix(series, product, sp["pid"].to_list())
        attrs = pl.DataFrame({"pid": pm.pids}).join(sp.select("pid", "segment_id", "x", "y"),
                                                    on="pid", how="left")
        groups = group_rows(attrs["segment_id"].to_numpy())
        keys = sorted(groups)
        if not keys:
            continue
        early = np.array([d < FIRST_ORIGIN for d in pm.dates])
        Y = pm.Y - np.nanmean(pm.Y[:, early], axis=1, keepdims=True)
        xs, ys = attrs["x"].to_numpy(), attrs["y"].to_numpy()
        parts.append({"product": product, "segment": keys, "dates": pm.dates,
                      "x": np.array([xs[groups[k]].mean() for k in keys]),
                      "y": np.array([ys[groups[k]].mean() for k in keys]),
                      "Y": median_series(Y, groups, keys)})
    return make_set(parts)


# --------------------------------------------------------------------------- simple models


@dataclass
class Fits:
    """Per segment-track fits on acquisitions before one origin."""

    origin: date
    b0: np.ndarray  # (N, 2)
    b1: np.ndarray  # (N, 4)
    sigma: np.ndarray  # (N,)
    last: np.ndarray  # (N,) median of the last LAST_K observations
    shift: np.ndarray  # (N,) mean B1 residual of the last LAST_K observations


def fit_origin(s: ForecastSet, origin: date) -> Fits:
    n = len(s)
    out = Fits(origin, np.zeros((n, 2)), np.zeros((n, 4)), np.zeros(n), np.zeros(n), np.zeros(n))
    for c in range(len(s.day)):
        rows = np.flatnonzero(s.cal == c)
        before = s.day[c] < _day(origin)
        Y, t = s.Y[rows][:, before], s.t[c, before]
        M = np.isfinite(Y)
        out.b0[rows] = fit_masked(design("B0", t), Y, M)
        X1 = design("B1", t)
        out.b1[rows] = fit_masked(X1, Y, M)
        R = Y - out.b1[rows] @ X1.T
        out.sigma[rows] = np.fmax(robust_sigma(R), SIGMA_MIN)
        recent = np.cumsum(M[:, ::-1], axis=1)[:, ::-1] <= LAST_K  # the last LAST_K observed
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out.last[rows] = np.nanmedian(np.where(recent & M, Y, np.nan), axis=1)
            out.shift[rows] = np.nanmean(np.where(recent & M, R, np.nan), axis=1)
    return out


def simple_forecasts(s: ForecastSet, f: Fits) -> dict[str, np.ndarray]:
    """Model -> (N, T) forecast at every calendar step (only steps from the origin count)."""
    out = {m: np.zeros(s.Y.shape) for m in SIMPLE}
    for c in range(len(s.day)):
        rows = np.flatnonzero(s.cal == c)
        out["P"][rows] = f.last[rows, None]
        out["B0"][rows] = f.b0[rows] @ design("B0", s.t[c]).T
        out["B1"][rows] = f.b1[rows] @ design("B1", s.t[c]).T
        out["B1L"][rows] = out["B1"][rows] + f.shift[rows, None]
    return out


def target_mask(s: ForecastSet, origin: date, end: date) -> np.ndarray:
    d = s.day[s.cal]
    return np.isfinite(s.Y) & (d >= _day(origin)) & (d < _day(end))


# --------------------------------------------------------------------------- learned model


class Forecaster(nn.Module):
    """Returns the forecast's departure from B1 in units of sigma, at every calendar step."""

    def __init__(self, cfg: ForecastConfig = ForecastConfig()):
        super().__init__()
        self.inp = nn.Conv1d(N_HIST, cfg.width, 1)
        self.blocks = nn.Sequential(*[Block(cfg.width, cfg.kernel, d, cfg.dropout)
                                      for d in cfg.dilations])
        self.dec = nn.Sequential(
            nn.Linear(cfg.width + N_TARGET, cfg.hidden), nn.GELU(), nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden, cfg.hidden), nn.GELU(), nn.Linear(cfg.hidden, 4))
        nn.init.zeros_(self.dec[-1].weight)
        nn.init.zeros_(self.dec[-1].bias)

    def forward(self, hist: torch.Tensor, last: torch.Tensor, target: torch.Tensor
                ) -> torch.Tensor:
        h = self.blocks(self.inp(hist))  # (B, W, T)
        ctx = h.gather(2, last[:, None, None].expand(-1, h.shape[1], 1))[:, :, 0]
        T = target.shape[1]
        out = self.dec(torch.cat([ctx[:, None].expand(-1, T, -1), target], dim=2))
        return (out[..., :3] * target[..., -3:]).sum(-1) + out[..., 3]


class Tensors:
    """Series, calendars and fits for a list of origins on one device."""

    def __init__(self, s: ForecastSet, fits: list[Fits], device: str):
        def f32(a):
            return torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)

        self.device = device
        self.Y = f32(np.nan_to_num(s.Y))
        self.obs = torch.as_tensor(np.isfinite(s.Y), device=device)
        self.cal = torch.as_tensor(s.cal, device=device)
        self.day = torch.as_tensor(s.day, device=device)
        self.t = f32(s.t)
        w = 2 * np.pi * s.t
        self.sin, self.cos = f32(np.sin(w)), f32(np.cos(w))
        gap = np.diff(s.day, axis=1, prepend=s.day[:, :1]).clip(0, 3650)
        self.loggap, self.gap30 = f32(np.log1p(gap / 12.0)), f32(gap > 30)
        self.o_day = torch.as_tensor([_day(f.origin) for f in fits], device=device)
        self.o_t = f32(years_since_t0([f.origin for f in fits]))
        self.b0 = f32(np.stack([f.b0 for f in fits]))
        self.b1 = f32(np.stack([f.b1 for f in fits]))
        self.sigma = f32(np.stack([f.sigma for f in fits]))
        self.last = f32(np.stack([f.last for f in fits]))
        self.shift = f32(np.stack([f.shift for f in fits]))

    def batch(self, i: torch.Tensor, o: torch.Tensor) -> dict[str, torch.Tensor]:
        c = self.cal[i]
        t, sin, cos, day = self.t[c], self.sin[c], self.cos[c], self.day[c]
        b1, sigma = self.b1[o, i], self.sigma[o, i][:, None]
        line1 = b1[:, :1] + b1[:, 1:2] * t + b1[:, 2:3] * cos + b1[:, 3:4] * sin
        z = (self.Y[i] - line1) / sigma  # used as input before the origin, as target after
        o_day = self.o_day[o][:, None]
        before = (day < o_day) & self.obs[i]
        rel = t - self.o_t[o][:, None]
        hist = torch.stack([z.clamp(-50, 50), torch.ones_like(z), self.loggap[c],
                            self.gap30[c], rel, sin, cos], dim=1) * before[:, None]
        steps = torch.arange(t.shape[1], device=self.device)[None]
        last = torch.where(before, steps, -1).amax(1).clamp(min=0)
        b0 = self.b0[o, i]
        d_p = (self.last[o, i][:, None] - line1) / sigma
        d_0 = (b0[:, :1] + b0[:, 1:2] * t - line1) / sigma
        d_l = (self.shift[o, i][:, None] / sigma).expand_as(t)
        lead = (day - o_day).clamp(0, MAX_LEAD).float()
        coef = (b1[:, 1:4] / sigma).clamp(-CLIP, CLIP)[:, None].expand(-1, t.shape[1], -1)
        target = torch.cat([coef, torch.stack(
            [lead / 365.25, torch.log1p(lead / 12.0), sin, cos,
             d_p.clamp(-CLIP, CLIP), d_0.clamp(-CLIP, CLIP), d_l.clamp(-CLIP, CLIP)], dim=2)],
            dim=2)
        return {"hist": hist, "last": last, "target": target, "z": z, "line1": line1,
                "sigma": sigma, "day": day, "o_day": o_day, "obs": self.obs[i]}


def train(s: ForecastSet, tens: Tensors, cutoff: date, epochs: int, cfg: ForecastConfig,
          seed: int, on_epoch=None) -> tuple[Forecaster, list[float]]:
    """``tens`` must hold the fits of ``training_origins(cutoff)``, in that order.

    ``on_epoch(epoch, model)`` is called after every epoch (used to score the hindcast)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = tens.device
    model = Forecaster(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    n_o = len(tens.o_day)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        perm, orig = rng.permutation(len(s)), rng.integers(0, n_o, len(s))
        total, n = torch.zeros((), device=dev), 0
        for a in range(0, len(perm), cfg.batch):
            i = torch.as_tensor(perm[a:a + cfg.batch], device=dev)
            o = torch.as_tensor(orig[a:a + cfg.batch], device=dev)
            b = tens.batch(i, o)
            mask = (b["obs"] & (b["day"] >= b["o_day"]) & (b["day"] < _day(cutoff))
                    & (b["day"] < b["o_day"] + MAX_LEAD)).float()
            err = F.l1_loss(model(b["hist"], b["last"], b["target"]), b["z"], reduction="none")
            loss = (err * mask).sum() / mask.sum().clamp(min=1.0)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.detach() * len(i)
            n += len(i)
        history.append(float(total) / n)
        if on_epoch is not None:
            on_epoch(epoch, model)
    model.eval()
    return model, history


@torch.no_grad()
def predict(model: Forecaster, tens: Tensors, origin_index: int, batch: int = 2048
            ) -> np.ndarray:
    """(N, T) forecast in mm at every calendar step, from one of the origins in ``tens``."""
    was = model.training
    model.eval()
    out = []
    for a in range(0, len(tens.Y), batch):
        i = torch.arange(a, min(a + batch, len(tens.Y)), device=tens.device)
        b = tens.batch(i, torch.full_like(i, origin_index))
        f = model(b["hist"], b["last"], b["target"])
        out.append((b["line1"] + b["sigma"] * f).double().cpu().numpy())
    model.train(was)
    return np.concatenate(out)


# --------------------------------------------------------------------------- scoring


def mae(s: ForecastSet, forecast: np.ndarray, mask: np.ndarray, min_obs: int = 3) -> np.ndarray:
    """Per segment-track MAE over the masked steps; NaN with fewer than ``min_obs``."""
    err = np.where(mask, np.abs(forecast - np.nan_to_num(s.Y)), 0.0).sum(axis=1)
    n = mask.sum(axis=1)
    return np.where(n >= min_obs, err / np.maximum(n, 1), np.nan)


def block_mean(values: np.ndarray, block: np.ndarray) -> float:
    ok = np.isfinite(values)
    _, inv = np.unique(block[ok], return_inverse=True)
    return float((np.bincount(inv, weights=values[ok]) / np.bincount(inv)).mean())


def compare(mae_simple: np.ndarray, mae_learned: np.ndarray, block: np.ndarray) -> dict:
    """Paired MAE(simple) − MAE(learned); positive means the learned model is better."""
    r = block_bootstrap_mean(mae_simple - mae_learned, block)
    word = {"second model better": "TCN better", "first model better": "simple model better"}
    v = decide(r)
    return {**r, "verdict": word.get(v, v)}


def overall(verdicts: list[str]) -> str:
    """The A8 rule over regions."""
    if all(v == "TCN better" for v in verdicts):
        return "TCN better"
    if all(v == "simple model better" for v in verdicts):
        return "simple model better"
    if all(v in ("negligible", "no detectable difference") for v in verdicts):
        return "no material difference"
    return "mixed"


def h4_verdict(verdicts: list[str]) -> str:
    n = sum(v == "TCN better" for v in verdicts)
    return "supported" if n == 0 else "not supported" if n == len(verdicts) else "mixed"


# --------------------------------------------------------------------------- intervals


def lead_bin(s: ForecastSet, origin: date) -> np.ndarray:
    lead = s.day[s.cal] - _day(origin)
    return np.clip(np.digitize(lead, LEAD_BINS) - 1, 0, len(LEAD_BINS) - 2)


def conformal_quantiles(score: np.ndarray, bins: np.ndarray, level: float = LEVEL
                        ) -> np.ndarray:
    """Finite-sample ``level`` quantile of the scores per lead-time bin."""
    def q(v: np.ndarray) -> float:
        k = min(int(np.ceil((len(v) + 1) * level)), len(v))
        return float(np.partition(v, k - 1)[k - 1])

    pooled = q(score)
    return np.array([q(score[bins == b]) if (bins == b).sum() >= MIN_BIN else pooled
                     for b in range(len(LEAD_BINS) - 1)])


def interval_stats(y: np.ndarray, centre: np.ndarray, half: np.ndarray,
                   level: float = LEVEL) -> dict[str, float]:
    over = np.maximum(np.abs(y - centre) - half, 0.0)
    return {"coverage": float((over == 0).mean()), "width_mm": float(2 * half.mean()),
            "interval_score": float((2 * half + 2.0 / (1.0 - level) * over).mean())}


# --------------------------------------------------------------------------- motion class


def motion_class(s: ForecastSet, origin: date = TEST, v_max: float = 2.0, a_max: float = 2.0
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(class, velocity anomaly, acceleration anomaly) from data before ``origin`` only."""
    v, acc = np.zeros(len(s)), np.zeros(len(s))
    for c in range(len(s.day)):
        rows = np.flatnonzero(s.cal == c)
        before = s.day[c] < _day(origin)
        Y, t = s.Y[rows][:, before], s.t[c, before]
        M = np.isfinite(Y)
        v[rows] = fit_masked(design("B1", t), Y, M)[:, 1]
        Xq = np.column_stack([np.ones_like(t), t, t**2, np.cos(2 * np.pi * t),
                              np.sin(2 * np.pi * t)])
        acc[rows] = 2 * fit_masked(Xq, Y, M)[:, 2]
    group = np.array([f"{c}|{b}" for c, b in zip(s.cal, s.block, strict=True)])
    for g in np.unique(group):
        m = group == g
        v[m] -= np.median(v[m])
        acc[m] -= np.median(acc[m])
    cls = np.where(np.abs(acc) > a_max, "non-linear",
                   np.where(np.abs(v) > v_max, "trending", "stable"))
    return cls, v, acc


# --------------------------------------------------------------------------- experiment


@dataclass
class Stage:
    """Forecasts of every model from one yearly origin."""

    origin: date
    forecast: dict[str, np.ndarray]
    sigma: np.ndarray
    mask: np.ndarray
    seeds: list[np.ndarray] = field(default_factory=list)


def hindcast(s: ForecastSet, cfg: ForecastConfig, device: str, log=print
             ) -> tuple[Stage, int, dict]:
    """Forecast 2024 with everything trained before 2024; choose the epochs."""
    fits = [fit_origin(s, o) for o in training_origins(HINDCAST)]
    tens = Tensors(s, fits, device)
    f = fit_origin(s, HINDCAST)
    t_eval = Tensors(s, [f], device)
    mask, block = target_mask(s, HINDCAST, next_january(HINDCAST)), s.block
    snap: dict[int, list[np.ndarray]] = {e: [] for e in cfg.epoch_grid}
    losses = {}
    for seed in cfg.seeds:
        def keep(epoch, model):
            if epoch in snap:
                snap[epoch].append(predict(model, t_eval, 0))

        _, losses[seed] = train(s, tens, HINDCAST, max(cfg.epoch_grid), cfg, seed, keep)
    curve = {e: block_mean(mae(s, np.mean(p, axis=0), mask), block) for e, p in snap.items()}
    best = min(curve, key=curve.get)
    log(f"  hindcast error by epochs: { {e: round(v, 3) for e, v in curve.items()} } -> {best}")
    fc = simple_forecasts(s, f)
    fc[LEARNED] = np.mean(snap[best], axis=0)
    return (Stage(HINDCAST, fc, f.sigma, mask, snap[best]), best,
            {"epoch_curve": curve, "loss": losses})


def final(s: ForecastSet, cfg: ForecastConfig, epochs: int, device: str
          ) -> tuple[Stage, list[Forecaster]]:
    """Retrain on everything before 2025 and forecast 2025."""
    tens = Tensors(s, [fit_origin(s, o) for o in training_origins(TEST)], device)
    f = fit_origin(s, TEST)
    t_eval = Tensors(s, [f], device)
    models = [train(s, tens, TEST, epochs, cfg, seed)[0] for seed in cfg.seeds]
    preds = [predict(m, t_eval, 0) for m in models]
    fc = simple_forecasts(s, f)
    fc[LEARNED] = np.mean(preds, axis=0)
    return Stage(TEST, fc, f.sigma, target_mask(s, TEST, next_january(TEST)), preds), models


def rolling(s: ForecastSet, models: list[Forecaster], device: str
            ) -> dict[str, dict[str, np.ndarray]]:
    """Origin (ISO) -> model -> per-series MAE over the next ROLLING_DAYS days of 2025."""
    out = {}
    for o in month_starts(TEST, date(TEST.year, 10, 1)):
        end = date.fromordinal(o.toordinal() + ROLLING_DAYS)
        mask = target_mask(s, o, min(end, next_january(TEST)))
        if not mask.any():
            continue
        f = fit_origin(s, o)
        tens = Tensors(s, [f], device)
        fc = simple_forecasts(s, f)
        fc[LEARNED] = np.mean([predict(m, tens, 0) for m in models], axis=0)
        out[o.isoformat()] = {m: mae(s, v, mask) for m, v in fc.items()}
    return out


def own_line_error(s: ForecastSet, mask: np.ndarray) -> np.ndarray:
    """Not a forecast: MAE around a straight line fitted to the target year itself."""
    out = np.full(len(s), np.nan)
    for c in range(len(s.day)):
        rows = np.flatnonzero(s.cal == c)
        X = design("B0", s.t[c] - s.t[c].mean())
        M = mask[rows]
        Y = np.nan_to_num(s.Y[rows])
        fitted = fit_masked(X, Y, M) @ X.T
        n = M.sum(axis=1)
        with np.errstate(invalid="ignore"):
            out[rows] = np.where(n >= 8, np.where(M, np.abs(Y - fitted), 0).sum(axis=1)
                                 / np.maximum(n, 1), np.nan)
    return out
