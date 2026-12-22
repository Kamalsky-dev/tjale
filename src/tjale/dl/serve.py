"""Export the trained D5 detectors and score new segment-tracks with them.

``export_model`` writes, per region, the weights and a small JSON card to
``src/tjale/dl/weights/``. The weights are the all-series model of the D5 report (seed 100).
Its alarm threshold comes from the out-of-fold scores of the A6 cross-validation (recall 0.8
at 10 mm/yr), because the all-series model has no held-out series left in its own region.

``Scorer`` repeats the pipeline's steps on a request: B1 baseline per point fitted before
2024, residuals, median over the points of the segment, division by the pre-2024 robust
sigma, TCN. It calls the same functions as the benchmark.

What the scores are worth is in the A7 report: the detector shares its 2024-25 monitoring
period with its training data, and its advantage over a CUSUM did not survive a time-forward
holdout. This is a prototype, not a monitoring service.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from datetime import date
from functools import cache
from pathlib import Path

import numpy as np
import torch

from tjale import detect as dt
from tjale.baselines import ProductMatrix, residuals
from tjale.dl import d5

WEIGHTS = Path(__file__).parent / "weights"
MIN_BASELINE_DATES = 20  # serving guard: fewer dates than this overfit the 4-parameter B1
CAVEAT = ("Research prototype. The model was trained on series from the same 2024-25 period it "
          "monitors; its advantage over a CUSUM did not survive a time-forward holdout "
          "(reports/a7_d5_robustness_2020-2025.md).")


def available() -> list[str]:
    return sorted(p.stem.removeprefix("d5_") for p in WEIGHTS.glob("d5_*.json"))


class Scorer:
    """One exported detector. ``score`` takes the points of one segment on one EGMS track."""

    def __init__(self, region: str, folder: Path = WEIGHTS):
        self.card = json.loads((folder / f"d5_{region}.json").read_text(encoding="utf-8"))
        blob = (folder / f"d5_{region}.pt").read_bytes()
        if hashlib.sha256(blob).hexdigest() != self.card["sha256"]:
            raise ValueError(f"weights of {region} do not match their model card")
        cfg = self.card["config"] | {k: tuple(self.card["config"][k])
                                     for k in ("dilations", "dv_range")}
        self.model = d5.CausalTCN(d5.TrainConfig(**cfg))
        self.model.load_state_dict(torch.load(folder / f"d5_{region}.pt", map_location="cpu",
                                              weights_only=True))
        self.model.eval()

    def score(self, dates: list[date], disp_mm: np.ndarray) -> dict:
        """``disp_mm`` is (points, dates) in mm, NaN where missing; dates strictly increasing."""
        Y = np.asarray(disp_mm, dtype=float)
        if Y.ndim != 2 or Y.shape[1] != len(dates):
            raise ValueError("every point needs one value (or null) per date")
        if len(Y) < dt.MIN_POINTS:
            raise ValueError(f"a segment needs at least {dt.MIN_POINTS} points")
        if any(b <= a for a, b in zip(dates, dates[1:], strict=False)):
            raise ValueError("dates must be strictly increasing")
        mon = np.array([d >= dt.SPLIT for d in dates])
        pm = ProductMatrix("request", np.arange(len(Y)), list(dates), Y)
        R = dt.median_series(residuals(pm, None, "B1", dt.SPLIT), {"s": np.arange(len(Y))}, ["s"])
        obs = np.isfinite(R[0])
        if obs[~mon].sum() < MIN_BASELINE_DATES:
            raise ValueError(f"need at least {MIN_BASELINE_DATES} observed dates before {dt.SPLIT}")
        if obs[mon].sum() < 3:
            raise ValueError(f"need at least 3 observed dates from {dt.SPLIT} on")
        sigma = dt.robust_sigma(R[:, ~mon])
        if not np.isfinite(sigma[0]):
            raise ValueError("the series before the split has no variation")
        p = d5.predict(self.model, (R / sigma[:, None]).astype(np.float32),
                       d5.time_features(dates, len(dates))[None], "cpu")[0]
        idx = np.flatnonzero(obs & mon)
        h = self.card["threshold"]
        over = idx[p[idx] >= h]
        return {
            "model": self.card["region"], "threshold": h,
            "alarm": bool(len(over)),
            "first_alarm": dates[over[0]].isoformat() if len(over) else None,
            "max_probability": float(p[idx].max()),
            "sigma_mm": float(sigma[0]),
            "dates": [dates[i].isoformat() for i in idx],
            "probability": [float(v) for v in p[idx]],
            "beyond_training_period": dates[-1] > date.fromisoformat(self.card["last_date"]),
            "caveat": CAVEAT,
        }


@cache
def scorer(region: str) -> Scorer:
    return Scorer(region)


def export_model(region: str, release: str = "2020-2025", level: str = "L2B",
                 folder: Path = WEIGHTS) -> Path:
    """Rerun A6 for one region, then save the all-series model with the A6 threshold."""
    from tjale.h1 import build_segtracks

    cfg, device = d5.TrainConfig(), d5.device_name()
    tracks, _ = build_segtracks(region, release, level, models=("B1",))
    s = d5.series_set(tracks)
    sc, _ = d5.cross_validate(s, cfg, device)
    op = dt.operating_point(d5.pooled(s, sc), d5.H_GRID, dt.RECALL)
    model, _ = d5.train_model(s, np.arange(len(s)), cfg, seed=100, device=device)
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / f"d5_{region}.pt"
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, out)
    card = {
        "region": region, "release": release, "level": level,
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "threshold": op["h"],
        "threshold_source": "A6 out-of-fold scores, recall 0.8 at 10 mm/yr",
        "a6_false_alarms_per_100_track_km_yr": op["fa_100km_yr"],
        "n_series": len(s), "last_date": max(st.dates[-1] for st in tracks).isoformat(),
        "seed": 100, "torch": torch.__version__, "config": asdict(cfg),
        "caveat": CAVEAT,
        "data": "Trained on series derived from EGMS, © European Union, Copernicus Land "
                "Monitoring Service.",
    }
    out.with_suffix(".json").write_text(json.dumps(card, indent=2, ensure_ascii=False) + "\n",
                                        encoding="utf-8")
    return out
