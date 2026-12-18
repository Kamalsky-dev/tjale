"""Post-hoc diagnostic for A7 (not pre-registered): when do first false alarms fall?

Question: does D5-TF fail because it extrapolates beyond its one training year (alarms
concentrated in 2025), or because its clean-series probabilities are high throughout?
Retrains D5 (A6 recipe) and D5-TF with the A7 seeds and reports, at each detector's A4
operating threshold, the share of first false alarms in 2025 and the median clean-series
probability per half-year.

    python scripts/a7_posthoc_timing.py west_sweden north_malmbanan
"""

from __future__ import annotations

import json
import sys

import numpy as np

from tjale import config
from tjale import detect as dt
from tjale.dl import a7, d5
from tjale.h1 import build_segtracks


def day(s: str) -> int:
    return int(np.datetime64(s, "D").astype(np.int64))


Y2025 = day("2025-01-01")
HALVES = (("2024H1", "2024-01-01", "2024-07-01"), ("2024H2", "2024-07-01", "2025-01-01"),
          ("2025H1", "2025-01-01", "2025-07-01"), ("2025H2", "2025-07-01", "2026-01-01"))
RAMP = [a7.Inj("ramp", dt.DV_PRIMARY)]


def d2_timing(s: d5.SeriesSet) -> dict:
    sc = a7.classic_scores("D2", s, np.arange(len(s)), RAMP)
    i = int(dt.pick_h(sc["ramp_10"].mean(0)[None], dt.RECALL)[0])
    z = np.where(s.mon, s.z, np.nan).astype(float)
    _, first = dt.run_detector("cusum", z, dt.H_GRID["D2"][i:i + 1],
                               t0_idx=np.zeros(len(s), int))
    f = first[:, 0]
    days = s.day[np.arange(len(s)), np.clip(f, 0, None)][f >= 0]
    return {"n_first_false_alarms": int(len(days)), "share_in_2025": float((days >= Y2025).mean())}


def d5_timing(s: d5.SeriesSet, s_train: d5.SeriesSet | None, device: str) -> dict:
    folds_test = d5.fold_of_segments(s, 5)
    train = s if s_train is None else s_train
    folds_train = folds_test if s_train is None else a7.train_folds(s_train, s, 5)
    p = np.zeros(s.z.shape, dtype=np.float32)
    det = np.zeros((len(s), len(d5.H_GRID)), dtype=bool)
    for k in range(5):
        te = np.flatnonzero(folds_test == k)
        model, _ = d5.train_model(train, np.flatnonzero(folds_train != k), d5.TrainConfig(),
                                  seed=k, device=device)
        p[te] = d5.predict(model, s.z[te], s.static[te], device)
        det[te] = a7.d5_scores(model, s, te, RAMP, device)["ramp_10"]
    h = d5.H_GRID[int(dt.pick_h(det.mean(0)[None], dt.RECALL)[0])]
    obs_mon = np.isfinite(s.z) & s.mon
    hit = (p >= h) & obs_mon
    days = s.day[np.arange(len(s)), np.argmax(hit, 1)][hit.any(1)]
    level = {}
    for lab, a, b in HALVES:
        sel = obs_mon & (s.day >= day(a)) & (s.day < day(b))
        level[lab] = float(np.median(p[sel])) if sel.any() else None
    return {"threshold": float(h), "n_first_false_alarms": int(len(days)),
            "share_in_2025": float((days >= Y2025).mean()),
            "median_clean_prob_by_halfyear": level}


def main(regions: list[str]) -> None:
    device = d5.device_name()
    out = {}
    for region in regions:
        tracks, _ = build_segtracks(region, models=("B1",))
        s = d5.series_set(tracks)
        del tracks
        with a7.split_at(a7.TF_SPLIT):
            tracks_tf, _ = build_segtracks(region, models=("B1",))
            s_tf = a7.truncate(d5.series_set(tracks_tf))
        del tracks_tf
        obs_mon = np.isfinite(s.z) & s.mon
        out[region] = {
            "share_of_monitoring_acquisitions_in_2025": float((s.day[obs_mon] >= Y2025).mean()),
            "D2": d2_timing(s),
            "D5": d5_timing(s, None, device),
            "D5-TF": d5_timing(s, s_tf, device),
        }
        print(region, json.dumps(out[region], indent=1), flush=True)
    path = config.repo_root() / "reports" / "a7_posthoc_timing_2020-2025.json"
    path.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
