"""D5: a learned change detector on segment-track residual series (PREREGISTRATION.md, A6).

A small causal temporal convolutional network (TCN) reads one segment-track's B1 residual
series, acquisition by acquisition, and outputs at each monitoring acquisition the
probability that a ground-motion change has started by then. It is trained with synthetic
changes injected into real, presumed-stable series (velocity ramps and accelerations, both
signs, a range of sizes) and clean copies as negatives. It sees the irregular Sentinel-1
calendar through its inputs: time since the previous acquisition, a winter-gap flag, time of
year and time since the baseline fit.

Evaluation is the A4 benchmark unchanged. Each 5 km block is scored by a model that never
saw it: spatial 5-fold cross-validation, all tracks of a segment in the same fold. The
alarm rule is "probability ≥ h at any monitoring acquisition"; h is set, as for D1/D2,
so that recall = 0.8 at Δv = 10 mm/yr.

Needs PyTorch: ``pip install -e ".[dl]"`` (GPU optional).
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from tjale import detect as dt
from tjale.baselines import years_since_t0

N_FEATURES = 8
H_GRID = 1.0 / (1.0 + np.exp(-np.linspace(-15.0, 15.0, 1501)))  # thresholds on probability


@dataclass(frozen=True)
class TrainConfig:
    """Pre-registered in A6. Not tuned on EGMS data."""

    width: int = 32
    dilations: tuple[int, ...] = (1, 2, 4, 8, 16)
    kernel: int = 3
    dropout: float = 0.1
    epochs: int = 60
    batch: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-4
    p_clean: float = 0.5
    dv_range: tuple[float, float] = (2.0, 40.0)  # mm/yr, log-uniform
    folds: int = 5


# --------------------------------------------------------------------------- data


@dataclass
class SeriesSet:
    """Segment-track series of one region, padded to a common length T (left-aligned)."""

    keys: np.ndarray  # "product|segment"
    segment: np.ndarray
    block: np.ndarray  # 5 km block of the segment-track centre (bootstrap unit)
    exposure_km_yr: np.ndarray
    z: np.ndarray  # (N, T) residual / sigma, NaN where missing or padding
    mon: np.ndarray  # (N, T) bool, monitoring acquisition (product calendar)
    tyear: np.ndarray  # (N, T) years since 2021-01-01
    day: np.ndarray  # (N, T) days since 1970 (datetime64[D] as int), for delays
    static: np.ndarray  # (N, N_FEATURES - 2, T) time features
    sigma: np.ndarray  # (N,) mm
    t0_step: np.ndarray  # (N,) A4 injection start as a step index
    x: np.ndarray = field(default_factory=lambda: np.zeros(0))
    y: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def __len__(self) -> int:
        return len(self.keys)


def time_features(dates: list[date], T: int) -> np.ndarray:
    """(6, T): log(1 + days since previous acquisition / 12), gap > 30 days, monitoring,
    years since the baseline split (0 before), sin and cos of the day of year."""
    n = len(dates)
    out = np.zeros((6, T), dtype=np.float32)
    days = np.array([(d - dates[0]).days for d in dates], dtype=float)
    step = np.diff(days, prepend=days[0])
    out[0, :n] = np.log1p(step / 12.0)
    out[1, :n] = step > 30
    mon = np.array([d >= dt.SPLIT for d in dates])
    out[2, :n] = mon
    out[3, :n] = np.clip([(d - dt.SPLIT).days / 365.25 for d in dates], 0.0, None)
    doy = np.array([d.timetuple().tm_yday for d in dates]) / 365.25
    out[4, :n] = np.sin(2 * np.pi * doy)
    out[5, :n] = np.cos(2 * np.pi * doy)
    return out


def series_set(tracks: list[dt.SegTrack], model: str = "B1") -> SeriesSet:
    """The same series, the same validity rule and the same A4 t0 as ``detect.scores``."""
    T = max(len(st.dates) for st in tracks)
    parts = {k: [] for k in ("keys", "segment", "block", "exp", "z", "mon", "tyear", "day",
                             "static", "sigma", "t0", "x", "y")}
    for st in tracks:
        R = st.R[model]
        mon = st.mon
        sigma = dt.robust_sigma(R[:, ~mon])
        valid = ~np.isnan(sigma) & (st.t0_idx >= 0) & (np.isfinite(R[:, mon]).sum(axis=1) >= 3)
        rows = np.flatnonzero(valid)
        if not len(rows):
            continue
        n_d = len(st.dates)
        z = np.full((len(rows), T), np.nan, dtype=np.float32)
        z[:, :n_d] = R[rows] / sigma[rows, None]
        m = np.zeros((len(rows), T), dtype=bool)
        m[:, :n_d] = mon
        ty = np.zeros((len(rows), T), dtype=np.float64)
        ty[:, :n_d] = years_since_t0(st.dates)
        ty[:, n_d:] = ty[:, n_d - 1:n_d]
        dd = np.zeros((len(rows), T), dtype=np.int64)
        dd[:, :n_d] = np.array(st.dates, dtype="datetime64[D]").astype(np.int64)
        first_mon = int(np.argmax(mon))
        parts["keys"] += [f"{st.product_id}|{st.keys[r]}" for r in rows]
        parts["segment"] += [st.keys[r] for r in rows]
        parts["block"] += [f"{int(st.x[r] // dt.BLOCK_M)}_{int(st.y[r] // dt.BLOCK_M)}"
                           for r in rows]
        parts["exp"].append(np.full(len(rows), dt.SEG_KM * st.monitoring_years))
        parts["z"].append(z)
        parts["mon"].append(m)
        parts["tyear"].append(ty)
        parts["day"].append(dd)
        parts["static"].append(np.repeat(time_features(st.dates, T)[None], len(rows), axis=0))
        parts["sigma"].append(sigma[rows])
        parts["t0"].append(first_mon + st.t0_idx[rows])
        parts["x"].append(st.x[rows])
        parts["y"].append(st.y[rows])
    cat = np.concatenate
    return SeriesSet(np.array(parts["keys"]), np.array(parts["segment"]),
                     np.array(parts["block"]), cat(parts["exp"]), cat(parts["z"]),
                     cat(parts["mon"]), cat(parts["tyear"]), cat(parts["day"]),
                     cat(parts["static"]), cat(parts["sigma"]), cat(parts["t0"]),
                     cat(parts["x"]), cat(parts["y"]))


def fold_of_segments(s: SeriesSet, folds: int, seed: int = 0) -> np.ndarray:
    """Fold per series. Folds are 5 km blocks of the segment (mean centre over its tracks),
    shuffled with ``seed`` and dealt round-robin; all tracks of a segment share a fold."""
    seg_x: dict[str, list[float]] = {}
    seg_y: dict[str, list[float]] = {}
    for g, x, y in zip(s.segment, s.x, s.y, strict=True):
        seg_x.setdefault(g, []).append(x)
        seg_y.setdefault(g, []).append(y)
    seg_block = {g: f"{int(np.mean(seg_x[g]) // dt.BLOCK_M)}_{int(np.mean(seg_y[g]) // dt.BLOCK_M)}"
                 for g in seg_x}
    blocks = np.array(sorted(set(seg_block.values())))
    order = np.random.default_rng(seed).permutation(len(blocks))
    fold_of_block = {blocks[b]: i % folds for i, b in enumerate(order)}
    return np.array([fold_of_block[seg_block[g]] for g in s.segment])


# --------------------------------------------------------------------------- model


class CausalConv(nn.Module):
    def __init__(self, c_in: int, c_out: int, kernel: int, dilation: int):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(c_in, c_out, kernel, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.pad, 0)))


class Block(nn.Module):
    def __init__(self, width: int, kernel: int, dilation: int, dropout: float):
        super().__init__()
        self.c1 = CausalConv(width, width, kernel, dilation)
        self.c2 = CausalConv(width, width, kernel, dilation)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.gelu(self.c1(x)))
        h = self.drop(F.gelu(self.c2(h)))
        return x + h


class CausalTCN(nn.Module):
    """Output at step t depends only on inputs at steps ≤ t."""

    def __init__(self, cfg: TrainConfig = TrainConfig(), n_features: int = N_FEATURES):
        super().__init__()
        self.inp = nn.Conv1d(n_features, cfg.width, 1)
        self.blocks = nn.Sequential(*[Block(cfg.width, cfg.kernel, d, cfg.dropout)
                                      for d in cfg.dilations])
        self.head = nn.Conv1d(cfg.width, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, C, T) -> (B, T) logits
        return self.head(self.blocks(self.inp(x)))[:, 0]


def assemble(z: torch.Tensor, static: torch.Tensor) -> torch.Tensor:
    obs = torch.isfinite(z)
    zf = torch.where(obs, z, torch.zeros_like(z)).clamp(-50.0, 50.0)
    return torch.cat([zf[:, None], obs[:, None].float(), static], dim=1)


# --------------------------------------------------------------------------- training


def augment(z: torch.Tensor, mon: torch.Tensor, tyear: torch.Tensor, sigma: torch.Tensor,
            cfg: TrainConfig, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Random changes for a batch: half clean, half a ramp or an acceleration from t0.

    Returns (z with injections, per-step labels: 1 from t0 on for injected series).
    """
    B, T = z.shape
    dev = z.device
    obs_mon = torch.isfinite(z) & mon
    from_end = torch.flip(torch.cumsum(torch.flip(obs_mon.int(), [1]), 1), [1])
    cand = (obs_mon & (from_end > 2)).float()
    cand[cand.sum(1) == 0] = obs_mon[cand.sum(1) == 0].float()  # very short series
    t0 = torch.multinomial(cand + 1e-12, 1, generator=gen)[:, 0]
    tau = (tyear - tyear.gather(1, t0[:, None])).clamp(min=0.0)
    lo, hi = np.log(cfg.dv_range[0]), np.log(cfg.dv_range[1])
    mag = torch.exp(lo + (hi - lo) * torch.rand(B, device=dev, generator=gen))
    sign = torch.where(torch.rand(B, device=dev, generator=gen) < 0.5, -1.0, 1.0)
    quad = torch.rand(B, device=dev, generator=gen) < 0.5
    shape = torch.where(quad[:, None], tau**2, tau)
    injected = torch.rand(B, device=dev, generator=gen) >= cfg.p_clean
    s = (injected.float() * sign * mag)[:, None] * shape / sigma[:, None]
    steps = torch.arange(T, device=dev)[None, :]
    y = (injected[:, None] & (steps >= t0[:, None])).float()
    return z + s, y


def train_model(s: SeriesSet, rows: np.ndarray, cfg: TrainConfig, seed: int,
                device: str) -> tuple[CausalTCN, list[float]]:
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    model = CausalTCN(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    tens = _tensors(s, rows, device)
    rng = np.random.default_rng(seed)
    history = []
    model.train()
    for _ in range(cfg.epochs):
        perm = rng.permutation(len(rows))
        total, n = 0.0, 0
        for b0 in range(0, len(perm), cfg.batch):
            b = torch.as_tensor(perm[b0:b0 + cfg.batch], device=device)
            z, y = augment(tens["z"][b], tens["mon"][b], tens["tyear"][b], tens["sigma"][b],
                           cfg, gen)
            logits = model(assemble(z, tens["static"][b]))
            mask = torch.isfinite(z) & tens["mon"][b]
            loss = F.binary_cross_entropy_with_logits(logits[mask], y[mask])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(b)
            n += len(b)
        history.append(total / n)
    model.eval()
    return model, history


def _tensors(s: SeriesSet, rows: np.ndarray, device: str) -> dict[str, torch.Tensor]:
    return {
        "z": torch.as_tensor(s.z[rows], dtype=torch.float32, device=device),
        "mon": torch.as_tensor(s.mon[rows], device=device),
        "tyear": torch.as_tensor(s.tyear[rows], dtype=torch.float32, device=device),
        "static": torch.as_tensor(s.static[rows], dtype=torch.float32, device=device),
        "sigma": torch.as_tensor(s.sigma[rows], dtype=torch.float32, device=device),
    }


@torch.no_grad()
def predict(model: CausalTCN, z: np.ndarray, static: np.ndarray, device: str,
            batch: int = 1024) -> np.ndarray:
    out = []
    for b0 in range(0, len(z), batch):
        zz = torch.as_tensor(z[b0:b0 + batch], dtype=torch.float32, device=device)
        st = torch.as_tensor(static[b0:b0 + batch], dtype=torch.float32, device=device)
        out.append(torch.sigmoid(model(assemble(zz, st))).cpu().numpy())
    return np.concatenate(out)


# --------------------------------------------------------------------------- evaluation


def a4_scores(model: CausalTCN, s: SeriesSet, rows: np.ndarray, device: str
              ) -> dict[str, np.ndarray]:
    """Clean max probability over monitoring; per Δv the running max from the A4 t0."""
    z, st = s.z[rows], s.static[rows]
    obs_mon = np.isfinite(z) & s.mon[rows]
    p = predict(model, z, st, device)
    out = {"clean_max": np.where(obs_mon, p, 0.0).max(axis=1)}
    t0 = s.t0_step[rows]
    steps = np.arange(z.shape[1])[None, :]
    after = steps >= t0[:, None]
    tau = np.clip(s.tyear[rows] - s.tyear[rows, t0][:, None], 0.0, None)
    for dv in dt.DV:
        pi = predict(model, z + dv * tau / s.sigma[rows, None], st, device)
        pi = np.where(obs_mon & after, pi, 0.0)
        out[f"run_{dv:g}"] = np.maximum.accumulate(pi, axis=1)
    return out


def pooled(s: SeriesSet, sc: dict[str, np.ndarray], h: np.ndarray = H_GRID) -> dt.Pooled:
    """Pooled in A6 terms: alarms = 1 if the clean series ever reaches h."""
    alarms = (sc["clean_max"][:, None] >= h[None, :]).astype(np.int32)
    detected = {dv: sc[f"run_{dv:g}"][:, -1][:, None] >= h[None, :] for dv in dt.DV}
    run = sc[f"run_{dt.DV_PRIMARY:g}"]
    delay = np.full((len(s), len(h)), np.nan)
    t0_day = s.day[np.arange(len(s)), s.t0_step]
    for i in range(len(s)):
        idx = np.searchsorted(run[i], h, side="left")  # running max is non-decreasing
        ok = idx < run.shape[1]
        delay[i, ok] = s.day[i, idx[ok]] - t0_day[i]
    return dt.Pooled(s.keys, s.block, s.exposure_km_yr, alarms, detected, delay)


def cross_validate(s: SeriesSet, cfg: TrainConfig, device: str, log=print
                   ) -> tuple[dict[str, np.ndarray], list[dict]]:
    """Out-of-fold A4 scores for every series, and a training log per fold."""
    folds = fold_of_segments(s, cfg.folds)
    T = s.z.shape[1]
    sc = {"clean_max": np.zeros(len(s))}
    for dv in dt.DV:
        sc[f"run_{dv:g}"] = np.zeros((len(s), T))
    logs = []
    for k in range(cfg.folds):
        test = np.flatnonzero(folds == k)
        train = np.flatnonzero(folds != k)
        t_start = time.time()
        model, hist = train_model(s, train, cfg, seed=k, device=device)
        part = a4_scores(model, s, test, device)
        for key, v in part.items():
            sc[key][test] = v
        logs.append({"fold": k, "train_series": len(train), "test_series": len(test),
                     "first_epoch_loss": hist[0], "last_epoch_loss": hist[-1],
                     "seconds": time.time() - t_start})
        log(f"  fold {k}: {len(train)} train / {len(test)} test series, loss "
            f"{hist[0]:.3f} -> {hist[-1]:.3f}, {time.time() - t_start:.0f} s")
    return sc, logs


def device_name() -> str:
    if torch.cuda.is_available():
        return "cuda"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return "cpu"
