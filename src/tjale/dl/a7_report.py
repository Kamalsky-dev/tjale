"""Run the A7 robustness checks for D5 and write the report (PREREGISTRATION.md, A7)."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from tjale import config
from tjale import detect as dt
from tjale.dl import a7, d5
from tjale.dl.report import _md

TARGET = dt.RECALL
NAMES = {"D1": "D1 (robust z)", "D2": "D2 (CUSUM)", "D5": "D5 (A6 recipe)",
         "D5-TF": "D5-TF (trained before 2024)"}
GRID = {"D1": dt.H_GRID["D1"], "D2": dt.H_GRID["D2"], "D5": d5.H_GRID, "D5-TF": d5.H_GRID}


def _curve(s: d5.SeriesSet, sc: a7.Scores, name: str) -> tuple[np.ndarray, np.ndarray]:
    return sc["clean"].sum(axis=0) / s.exposure_km_yr.sum() * 100, sc[name].mean(axis=0)


def figure(curves: dict, path: Path) -> None:
    import matplotlib.pyplot as plt

    colours = {"D1": "#999999", "D2": "#191919", "D5": "#257de0", "D5-TF": "#e07b25"}
    shapes = list(next(iter(curves.values())))
    regions = list(curves)
    fig, axes = plt.subplots(len(regions), len(shapes), figsize=(3.4 * len(shapes),
                             3.0 * len(regions)), squeeze=False)
    for r, region in enumerate(regions):
        for c, shape in enumerate(shapes):
            ax = axes[r][c]
            for det, (fa, rec) in curves[region][shape].items():
                ok = fa > 0
                ax.plot(fa[ok], rec[ok], color=colours[det], lw=1.6 if "D5" in det else 1.1,
                        label=det)
            ax.axvline(a7.BUDGET, color="#cccccc", lw=0.8, ls=":")
            ax.set_xscale("log")
            ax.set_xlim(0.5, 300)
            ax.set_ylim(0, 1)
            ax.set_title(f"{region}: {shape} {a7.PRIMARY[shape]:g}", fontsize=9, loc="left")
            ax.tick_params(labelsize=7)
            ax.spines[["top", "right"]].set_visible(False)
            if r == len(regions) - 1:
                ax.set_xlabel("false-alarmed segment-tracks per 100 track-km-yr", fontsize=7)
        axes[r][0].set_ylabel("recall", fontsize=8)
    axes[0][-1].legend(frameon=False, fontsize=7, loc="lower right")
    fig.suptitle("A7: D5 on a time-forward holdout and on change shapes it was not trained "
                 "on (dotted line: budget of 10)", fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(regions: list[str], release: str = "2020-2025", level: str = "L2B") -> Path:
    from tjale.h1 import build_segtracks

    device = d5.device_name()
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else "none (CPU)"
    print(f"device: {device} ({gpu})", flush=True)
    injs = a7.all_injections()
    unit_inj = a7.Inj("ramp", dt.DV_PRIMARY, unit_t0=True)
    ramp_only = [a7.Inj("ramp", dv) for dv in dt.DV]
    p1_rows, p2_rows, sections, curves, dump = [], {s: [] for s in a7.HELD_OUT}, [], {}, {}

    for region in regions:
        print(f"{region}: A4 series (split {dt.SPLIT})", flush=True)
        tracks, info = build_segtracks(region, release, level, models=("B1",))
        s = d5.series_set(tracks)
        del tracks
        print(f"{region}: time-forward training series (split {a7.TF_SPLIT}, cut at "
              f"{a7.TF_END})", flush=True)
        with a7.split_at(a7.TF_SPLIT):
            tracks_tf, _ = build_segtracks(region, release, level, models=("B1",))
            s_tf = a7.truncate(d5.series_set(tracks_tf))
        del tracks_tf
        u = a7.units(s)

        print(f"{region}: D1/D2 on {len(s):,} series", flush=True)
        sc = {det: a7.classic_scores(det, s, np.arange(len(s)), injs + [unit_inj], u.t0_step)
              for det in ("D1", "D2")}
        print(f"{region}: D5, A6 recipe, seed round 0", flush=True)
        sc["D5"], logs = a7.cross_validated(s, injs + [unit_inj], device, 0,
                                            unit_t0=u.t0_step)
        print(f"{region}: D5-TF on {len(s_tf):,} training series", flush=True)
        sc["D5-TF"], logs_tf = a7.cross_validated(s, injs, device, 0, s_train=s_tf)
        seed_sc = {0: sc["D5"]}
        for r in a7.SEEDS[1:]:
            print(f"{region}: D5 seed round {r}", flush=True)
            seed_sc[r], _ = a7.cross_validated(s, ramp_only, device, r)

        # ---- part 1: time-forward holdout
        P = {k: a7.pooled(s, v) for k, v in sc.items()}
        target = min(TARGET, *(P[k].detected[dt.DV_PRIMARY].mean(axis=0).max()
                               for k in ("D2", "D5-TF")))
        op = {k: dt.operating_point(P[k], GRID[k], target) for k in P}
        boot = dt.paired_bootstrap(P["D2"], P["D5-TF"], target)
        p1_rows.append({"region": region, "target_recall": target,
                        "fa1_D2": op["D2"]["fa_100km_yr"], "fa1_D5": op["D5"]["fa_100km_yr"],
                        "fa1_D5TF": op["D5-TF"]["fa_100km_yr"],
                        "estimate": op["D2"]["fa_100km_yr"] - op["D5-TF"]["fa_100km_yr"],
                        **boot})

        # ---- part 2: held-out shapes at a matched budget
        budget_rows = []
        for shape in ("ramp", *a7.HELD_OUT):
            name = f"{shape}_{a7.PRIMARY[shape]:g}"
            row = {"shape": name}
            for k in sc:
                i = a7.budget_index(sc[k]["clean"], s.exposure_km_yr)
                row[k] = float(sc[k][name][:, i].mean()) if i >= 0 else np.nan
            budget_rows.append(row)
            if shape in a7.HELD_OUT:
                pr = a7.paired_recall(s, sc["D2"], sc["D5"], name)
                p2_rows[shape].append({"region": region, "shape": name,
                                       "recall_D2": pr["recall_a"], "recall_D5": pr["recall_b"],
                                       "estimate": pr["estimate"], "ci_low": pr["ci_low"],
                                       "ci_high": pr["ci_high"], "n_failed": pr["n_failed"]})

        # descriptive: every shape and size at each detector's A4 operating point
        a4_idx = {k: int(dt.pick_h(P[k].detected[dt.DV_PRIMARY].mean(axis=0)[None, :],
                                   TARGET)[0]) for k in sc}
        a4_rows = [{"injection": "false alarms (per 100 track-km-yr)",
                    **{k: op[k]["fa_100km_yr"] if target == TARGET else np.nan for k in sc}}]
        for inj in injs:
            a4_rows.append({"injection": inj.name,
                            **{k: float(sc[k][inj.name][:, a4_idx[k]].mean()) for k in sc}})
        for shape in a7.SHAPES:
            name = f"delay:{shape}_{a7.PRIMARY[shape]:g}"
            a4_rows.append({"injection": f"median delay, days ({shape} "
                                         f"{a7.PRIMARY[shape]:g})",
                            **{k: float(np.nanmedian(sc[k][name][:, a4_idx[k]]))
                               for k in sc}})

        # ---- part 3: 2-of-n units
        unit_rows = []
        for k in ("D2", "D5"):
            for kk, label in ((1, "any track (1 of n)"), (2, "2 of n tracks")):
                o = a7.unit_op(u, sc[k], kk)
                unit_rows.append({"detector": k, "rule": label, **o})

        # ---- part 4: seeds
        seed_rows = []
        for r, ssc in seed_sc.items():
            p = a7.pooled(s, ssc)
            o = dt.operating_point(p, d5.H_GRID, TARGET)
            seed_rows.append({"seed round": r, "fa1_100km_yr": o["fa_100km_yr"],
                              **dt.fa_bootstrap(p, TARGET), "recall_dv5": o["recall_dv5"]})

        curves[region] = {shape: {k: _curve(s, sc[k], f"{shape}_{a7.PRIMARY[shape]:g}")
                                  for k in sc}
                          for shape in ("ramp", *a7.HELD_OUT)}
        dump[region] = {"part1": p1_rows[-1], "budget": budget_rows, "a4": a4_rows,
                        "units": unit_rows, "seeds": seed_rows, "folds": logs,
                        "folds_tf": logs_tf, "n_series": len(s), "n_tf": len(s_tf),
                        "n_units": len(u.keys)}
        sections.append(
            f"## {region}\n\n"
            f"- A4 series: {len(s):,} segment-tracks ({info['stable']:,} presumed-stable "
            f"points). D5-TF training series: {len(s_tf):,} (baseline before {a7.TF_SPLIT}, "
            f"monitoring {a7.TF_SPLIT.year}).\n"
            f"- Check: D2 scored by the A7 code gives {op['D2']['fa_100km_yr']:.3g} "
            f"false-alarmed segment-tracks per 100 track-km-yr at recall "
            f"{op['D2']['recall']:.3f} (A6 report: same series, same t0).\n\n"
            f"### Recall at the matched budget ({a7.BUDGET:g} per 100 track-km-yr)\n\n"
            f"{_md(budget_rows)}\n\n"
            f"### Recall at each detector's A4 operating point (recall 0.8 on the ramp)\n\n"
            f"Sizes: ramp Δv in mm/yr; step and settlement in mm; seasonal amplitude in mm.\n\n"
            f"{_md(a4_rows)}\n\n"
            f"### 2-of-n confirmation ({len(u.keys):,} units; false-alarmed units per 100 km "
            f"of corridor per year at recall 0.8)\n\n{_md(unit_rows)}\n\n"
            f"### Training seeds (A6 recipe; seed round 0 reproduces A6)\n\n"
            f"{_md(seed_rows)}\n\n"
            f"### D5-TF training (out-of-fold)\n\n{_md(logs_tf)}\n"
        )

    v1 = a7.verdict(p1_rows, "D5 advantage survives", "D2 better",
                    "does not survive in both regions")
    v2 = {shape: a7.verdict(rows, "D5 better", "D2 better", "mixed / no difference")
          for shape, rows in p2_rows.items()}
    fig = config.repo_root() / "reports" / "figures" / f"a7_d5_robustness_{release}.png"
    figure(curves, fig)
    (config.repo_root() / "reports" / f"a7_d5_robustness_{release}.json").write_text(
        json.dumps({"device": device, "gpu": gpu, "torch": torch.__version__,
                    "verdict_part1": v1, "verdict_part2": v2, "regions": dump},
                   indent=2, default=float))
    out = config.repo_root() / "reports" / f"a7_d5_robustness_{release}.md"
    p2_flat = [r for rows in p2_rows.values() for r in rows]
    out.write_text(
        f"# A7: is D5's advantage robust? — EGMS {level} {release}\n\n"
        f"Generated {datetime.now():%Y-%m-%d %H:%M}. Design fixed in PREREGISTRATION.md "
        f"amendment A7, committed after the A6 results and before any A7 model was trained "
        f"or any new change shape injected. Code: `src/tjale/dl/a7.py`. Hardware: {gpu}; "
        f"PyTorch {torch.__version__}.\n\n"
        f"## Part 1 (primary): time-forward holdout\n\n"
        f"D5-TF never saw an acquisition from 2024 or later in training; it scores the "
        f"unchanged A4 benchmark out-of-fold. False-alarmed segment-tracks per 100 "
        f"track-km-yr at recall 0.8 (Δv = 10 mm/yr); the CI is for FA(D2) − FA(D5-TF).\n\n"
        f"**Verdict (A7 rule): {v1}.**\n\n{_md(p1_rows)}\n\n"
        f"## Part 2 (primary): change shapes D5 was not trained on\n\n"
        f"Recall at a matched budget of {a7.BUDGET:g} false-alarmed segment-tracks per 100 "
        f"track-km-yr; the CI is for recall(D5) − recall(D2).\n\n"
        + "".join(f"- **{shape}: {v}.**\n" for shape, v in v2.items())
        + f"\n{_md(p2_flat)}\n\n![A7](figures/{fig.name})\n\n"
        + "Shapes: step = −S from t0; settlement = −S·(1 − exp(−τ/0.25 yr)); seasonal = "
          "+A·min(τ, 1 yr)·cos(2π(t − mid-February)).\n\n"
        + "\n".join(sections)
        + "\n## Stated limitations\n\n"
          "- All shapes are synthetic and added to presumed-stable series; real precursors "
          "may look like none of them.\n"
          "- Train and test use the same presumed-stable points, chosen with EGMS "
          "whole-release attributes (look-ahead stated in the H1 report).\n"
          "- D5-TF sees one monitoring year (2023) in training and two (2024-25) in test, "
          "and no Sentinel-1C acquisitions (2025); both are part of what is tested.\n",
        encoding="utf-8",
    )
    return out
