"""Run D5 against D1/D2 on the A4 benchmark and write the report (amendment A6)."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from tjale import config
from tjale import detect as dt
from tjale.dl import d5

TARGET = dt.RECALL


def _md(rows: list[dict]) -> str:
    cols = list(rows[0])
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(f"{v:.3g}" if isinstance(v, float) else str(v)
                                     for v in r.values()) + " |")
    return "\n".join(out)


def _op(name: str, p: dt.Pooled, h: np.ndarray, target: float = TARGET) -> dict:
    o = dt.operating_point(p, h, target)
    ci = dt.fa_bootstrap(p, target)
    return {"detector": name, "fa1_100km_yr": o["fa_100km_yr"], **ci,
            "recall_dv5": o["recall_dv5"], "recall_dv10": o["recall_dv10"],
            "recall_dv20": o["recall_dv20"], "median_delay_days": o["median_delay_days"],
            "n_series": o["n_series"]}


def _curve(p: dt.Pooled) -> tuple[np.ndarray, np.ndarray]:
    recall = p.detected[dt.DV_PRIMARY].mean(axis=0)
    fa = p.alarms.sum(axis=0) / p.exposure_km_yr.sum() * 100
    return fa, recall


def figure(curves: dict, path: Path) -> None:
    import matplotlib.pyplot as plt

    colours = {"D1": "#999999", "D2": "#191919", "D5": "#257de0"}
    fig, axes = plt.subplots(1, len(curves), figsize=(4.6 * len(curves), 3.6), squeeze=False)
    for ax, (region, cs) in zip(axes[0], curves.items(), strict=True):
        for name, (fa, rec) in cs.items():
            ok = fa > 0
            ax.plot(fa[ok], rec[ok], color=colours[name], lw=1.8 if name == "D5" else 1.2,
                    label=name)
        ax.axhline(TARGET, color="#cccccc", lw=0.8, ls=":")
        ax.set_xscale("log")
        ax.set_xlim(0.5, 300)
        ax.set_ylim(0, 1)
        ax.set_title(region, fontsize=10, loc="left")
        ax.set_xlabel("false-alarmed segment-tracks per 100 track-km-yr", fontsize=8)
        ax.tick_params(labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("recall, Δv = 10 mm/yr", fontsize=8)
    axes[0][-1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("D5 (learned TCN) vs D1/D2 on the A4 benchmark, B1 residuals, out-of-fold",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(regions: list[str], release: str = "2020-2025", level: str = "L2B") -> Path:
    from tjale.h1 import build_segtracks, pool, subset

    cfg = d5.TrainConfig()
    device = d5.device_name()
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else "none (CPU)"
    print(f"device: {device} ({gpu})", flush=True)
    sets, sections, primary, curves, logs_all = {}, [], [], {}, {}
    model_dir = config.repo_root() / "models"
    model_dir.mkdir(exist_ok=True)
    for region in regions:
        print(f"{region}: building segment-track series (B1)", flush=True)
        tracks, info = build_segtracks(region, release, level, models=("B1",))
        s = d5.series_set(tracks)
        sets[region] = s
        print(f"{region}: D5 5-fold spatial cross-validation on {len(s):,} series", flush=True)
        sc, logs = d5.cross_validate(s, cfg, device)
        logs_all[region] = logs
        p5 = d5.pooled(s, sc)
        p2c = subset(pool(tracks, "B1", "D2"), s.keys)
        p1c = subset(pool(tracks, "B1", "D1"), s.keys)
        p2, p1 = dt.first_alarm_only(p2c), dt.first_alarm_only(p1c)

        target = min(TARGET, *(p.detected[dt.DV_PRIMARY].mean(axis=0).max()
                               for p in (p2, p5)))
        o2 = dt.operating_point(p2, dt.H_GRID["D2"], target)
        o5 = dt.operating_point(p5, d5.H_GRID, target)
        boot = dt.paired_bootstrap(p2, p5, target)
        primary.append({"region": region, "target_recall": target,
                        "fa1_D2": o2["fa_100km_yr"], "fa1_D5": o5["fa_100km_yr"],
                        "estimate": o2["fa_100km_yr"] - o5["fa_100km_yr"], **boot,
                        "n_series": len(s)})
        ops = [_op("D1 (robust z)", p1, dt.H_GRID["D1"]), _op("D2 (CUSUM)", p2, dt.H_GRID["D2"]),
               _op("D5 (TCN)", p5, d5.H_GRID)]
        a4 = [{"detector": n, "fa_A4_count": dt.operating_point(p, dt.H_GRID[k], TARGET)
               ["fa_100km_yr"]} for n, p, k in (("D1", p1c, "D1"), ("D2", p2c, "D2"))]
        curves[region] = {"D1": _curve(p1), "D2": _curve(p2), "D5": _curve(p5)}
        a4_text = ", ".join(f"{r['detector']} {r['fa_A4_count']:.3g}" for r in a4)
        sections.append(
            f"## {region}\n\n"
            f"Series: {len(s):,} segment-tracks (presumed stable, A4), {info['stable']:,} "
            f"stable points.\n\n### Operating points (recall {TARGET} at Δv = "
            f"{dt.DV_PRIMARY:g} mm/yr), false-alarmed segment-tracks per 100 track-km-yr\n\n"
            f"{_md(ops)}\n\n"
            f"For comparison with the H1 report, the A4 count (every alarm, with resets) at "
            f"the same recall: {a4_text}. D5 has no reset, so its count equals its "
            f"first-alarm figure.\n\n"
            f"### Training (out-of-fold)\n\n{_md(logs)}\n"
        )

    # transfer between regions (descriptive)
    transfer = []
    if len(regions) == 2:
        for a, b in (regions, regions[::-1]):
            print(f"transfer: train on all of {a}, score {b}", flush=True)
            model, hist = d5.train_model(sets[a], np.arange(len(sets[a])), cfg, seed=100,
                                         device=device)
            torch.save(model.state_dict(), model_dir / f"d5_{a}_all.pt")
            sc = d5.a4_scores(model, sets[b], np.arange(len(sets[b])), device)
            o = _op(f"D5 trained on {a}", d5.pooled(sets[b], sc), d5.H_GRID)
            transfer.append({"scored region": b, **o})

    if all(r["ci_low"] > 0 for r in primary):
        verdict = "D5 better (fewer false alarms in both regions)"
    elif all(r["ci_high"] < 0 for r in primary):
        verdict = "D2 better (fewer false alarms in both regions)"
    else:
        verdict = "mixed / no difference"
    fig_path = config.repo_root() / "reports" / "figures" / f"d5_detector_{release}.png"
    figure(curves, fig_path)
    (config.repo_root() / "reports" / f"d5_training_{release}.json").write_text(
        json.dumps({"config": asdict(cfg), "device": device, "gpu": gpu,
                    "torch": torch.__version__, "folds": logs_all}, indent=2, default=str))
    n_params = sum(p.numel() for p in d5.CausalTCN(cfg).parameters())
    out = config.repo_root() / "reports" / f"d5_detector_{release}.md"
    out.write_text(
        f"# D5: learned change detector — EGMS {level} {release}\n\n"
        f"Generated {datetime.now():%Y-%m-%d %H:%M}. Design fixed in PREREGISTRATION.md "
        f"amendment A6 (committed before any D5 model was trained on EGMS data). Code: "
        f"`src/tjale/dl/d5.py`.\n\n"
        f"- Model: causal TCN, {len(cfg.dilations)} residual blocks (dilations "
        f"{', '.join(map(str, cfg.dilations))}), width {cfg.width}, {n_params:,} parameters. "
        f"Trained with synthetic ramps and accelerations ({cfg.dv_range[0]:g}–"
        f"{cfg.dv_range[1]:g} mm/yr, both signs) injected into real presumed-stable series; "
        f"half of each batch clean.\n"
        f"- Spatial {cfg.folds}-fold cross-validation by 5 km block; every series is scored "
        f"by a model that never saw its block. {cfg.epochs} epochs, AdamW, no tuning on EGMS "
        f"data. Hardware: {gpu}; PyTorch {torch.__version__}.\n"
        f"- Metric: false-alarmed segment-tracks per 100 track-km-yr (at most one false "
        f"alarm per series), the same for every detector. 95% CI: 2,000 resamples of 5 km "
        f"blocks with thresholds recalibrated in each.\n\n"
        f"## Primary comparison: FA(D2) − FA(D5)\n\n**Verdict (A6 rule): {verdict}**\n\n"
        f"{_md(primary)}\n\nPositive differences mean D5 has fewer false alarms.\n\n"
        f"![D5](figures/{fig_path.name})\n\n"
        + "\n".join(sections)
        + (f"\n## Transfer between regions (descriptive)\n\nOne model trained on every series "
           f"of one region, scored on the other region; threshold set on the scored "
           f"region as everywhere else.\n\n{_md(transfer)}\n" if transfer else "")
        + "\n## Stated limitations\n\n"
        "- D5 is trained on the same family of changes the benchmark injects (linear "
        "velocity changes), plus accelerations. Its advantage on this benchmark is an upper "
        "bound on its advantage against change shapes it has not seen.\n"
        "- Training and test series share the 2024-25 monitoring period (different places, "
        "same time). A region-wide artefact in that period could be learned as normal. The "
        "transfer rows give a partial check.\n"
        "- The presumed-stable filter has the look-ahead stated in the H1 report.\n",
        encoding="utf-8",
    )
    return out
