"""Run the A8 forecasting experiment and write its report, figure and page data."""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from pyproj import Transformer

from tjale import config
from tjale.baselines import block_bootstrap_mean
from tjale.dl import forecast as fc
from tjale.dl.d5 import device_name
from tjale.dl.report import _md
from tjale.s1 import EXCLUSIONS

MODELS = (*fc.SIMPLE, fc.LEARNED)
NAMES = {"P": "P (last level)", "B0": "B0 (line)", "B1": "B1 (line + season)",
         "B1L": "B1L (B1, level-shifted)", "TCN": "TCN (learned)"}
CLASSES = ("stable", "trending", "non-linear")
LEADS = ("0–90 days", "91–180 days", "181–270 days", "271–366 days")


def experiment(region: str, cfg: fc.ForecastConfig, device: str, release: str, level: str
               ) -> tuple[dict, dict]:
    """All A8 numbers for one region, and the arrays that the interactive page shows."""
    start = time.time()
    s = fc.build_set(region, release, level)
    block = s.block
    print(f"{region}: {len(s):,} segment-tracks, {len(np.unique(block))} blocks", flush=True)
    hind, epochs, info = fc.hindcast(s, cfg, device, log=lambda m: print(m, flush=True))
    test, models = fc.final(s, cfg, epochs, device)

    err_h = {m: fc.mae(s, hind.forecast[m], hind.mask) for m in MODELS}
    err_t = {m: fc.mae(s, test.forecast[m], test.mask) for m in MODELS}
    mae_h = {m: fc.block_mean(err_h[m], block) for m in MODELS}
    best = min(fc.SIMPLE, key=mae_h.get)
    floor = fc.own_line_error(s, test.mask)

    # ---- intervals, calibrated on the hindcast
    y = np.nan_to_num(s.Y)
    bins_h, bins_t = fc.lead_bin(s, fc.HINDCAST), fc.lead_bin(s, fc.TEST)
    cls, vel, acc = fc.motion_class(s)
    half, q_all, intervals = {}, {}, []
    for m in MODELS:
        score = np.abs(y - hind.forecast[m]) / hind.sigma[:, None]
        q = fc.conformal_quantiles(score[hind.mask], bins_h[hind.mask])
        q_all[m] = q.tolist()
        half[m] = q[bins_t] * test.sigma[:, None]
        t = test.mask
        row = {"model": m, **fc.interval_stats(y[t], test.forecast[m][t], half[m][t])}
        for k in CLASSES:
            tk = t & (cls == k)[:, None]
            row[f"coverage_{k}"] = fc.interval_stats(y[tk], test.forecast[m][tk],
                                                     half[m][tk])["coverage"]
        intervals.append(row)

    # ---- descriptive breakdowns
    classes = []
    for k in CLASSES:
        w = cls == k
        classes.append({"class": k, "n": int(w.sum()),
                        **{m: fc.block_mean(err_t[m][w], block[w]) for m in MODELS},
                        "own_line": fc.block_mean(floor[w], block[w]),
                        **{f"best_minus_TCN_{a}": b for a, b in
                           fc.compare(err_t[best][w], err_t["TCN"][w], block[w]).items()}})
    leads = []
    for b, label in enumerate(LEADS):
        mb = test.mask & (bins_t == b)
        if mb.any():
            leads.append({"lead": label, "n_obs": int(mb.sum()),
                          **{m: fc.block_mean(fc.mae(s, test.forecast[m], mb, 1), block)
                             for m in MODELS}})
    roll = [{"origin": o, **{m: fc.block_mean(e[m], block) for m in MODELS}}
            for o, e in fc.rolling(s, models, device).items()]
    seeds = [{"seed": k, "TCN": fc.block_mean(fc.mae(s, p, test.mask), block),
              **{f"best_minus_TCN_{a}": b for a, b in
                 fc.compare(err_t[best], fc.mae(s, p, test.mask), block).items()}}
             for k, p in zip(cfg.seeds, test.seeds, strict=True)]
    res = {
        "n_series": len(s), "n_blocks": int(len(np.unique(block))), "epochs": epochs,
        "epoch_curve": info["epoch_curve"], "comparator": best,
        "mae_hindcast": mae_h,
        "mae_test": {m: fc.block_mean(err_t[m], block) for m in MODELS},
        "median_mae_test": {m: float(np.nanmedian(err_t[m])) for m in MODELS},
        "own_line_2025": fc.block_mean(floor, block),
        "primary": fc.compare(err_t[best], err_t["TCN"], block),
        "vs_B1": fc.compare(err_t["B1"], err_t["TCN"], block),
        "hindcast_primary": fc.compare(err_h[best], err_h["TCN"], block),
        "simple_vs_B1": {m: block_bootstrap_mean(err_t["B1"] - err_t[m], block)
                         for m in fc.SIMPLE if m != "B1"},
        "share_TCN_better": float(np.nanmean(err_t["TCN"] < err_t[best])),
        "intervals": intervals, "quantiles": q_all, "classes": classes, "leads": leads,
        "rolling": roll, "seeds": seeds,
    }
    if region in EXCLUSIONS:
        lon, lat, r, label = EXCLUSIONS[region]
        x0, y0 = Transformer.from_crs("EPSG:4326", config.metric_crs(),
                                      always_xy=True).transform(lon, lat)
        away = np.hypot(s.x - x0, s.y - y0) > r
        res["without_mine"] = {"excluded": label, "n_series": int(away.sum()),
                               **{m: fc.block_mean(err_t[m][away], block[away])
                                  for m in MODELS},
                               **fc.compare(err_t[best][away], err_t["TCN"][away],
                                            block[away])}
    res["seconds"] = time.time() - start
    print(f"{region}: done in {res['seconds']:.0f} s", flush=True)
    arrays = {"product": s.product.astype(str), "segment": s.segment.astype(str), "cal": s.cal,
              "Y": s.Y, "day": s.day, "n_dates": s.n_dates, "sigma": test.sigma,
              "b1": fc.fit_origin(s, fc.TEST).b1, "cls": cls, "vel": vel, "acc": acc,
              "block": block, "floor": floor,
              **{f"f_{m}": test.forecast[m] for m in MODELS},
              **{f"h_{m}": half[m] for m in MODELS},
              **{f"e_{m}": err_t[m] for m in MODELS},
              **{f"eh_{m}": err_h[m] for m in MODELS}}
    return res, arrays


def arrays_path(region: str, release: str) -> Path:
    return config.data_dir() / "processed" / f"a8_forecast_{region}_{release}.npz"


def compute(regions: list[str], release: str = "2020-2025", level: str = "L2B") -> dict:
    """Train, score and save. The report is written from the saved results."""
    cfg, device = fc.ForecastConfig(), device_name()
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else "none (CPU)"
    print(f"device: {device} ({gpu})", flush=True)
    out = {}
    for region in regions:
        out[region], arrays = experiment(region, cfg, device, release, level)
        path = arrays_path(region, release)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **arrays)
    dump = {"generated": f"{datetime.now():%Y-%m-%d %H:%M}", "gpu": gpu,
            "torch": torch.__version__,
            "n_parameters": sum(p.numel() for p in fc.Forecaster(cfg).parameters()),
            "verdict_primary": fc.overall([r["primary"]["verdict"] for r in out.values()]),
            "verdict_h4": fc.h4_verdict([r["vs_B1"]["verdict"] for r in out.values()]),
            "regions": out}
    (config.repo_root() / "reports" / f"a8_forecast_{release}.json").write_text(
        json.dumps(dump, indent=2, default=float), encoding="utf-8")
    return dump


# --------------------------------------------------------------------------- report


def _r(v: float, n: int = 2) -> str:
    return f"{v:.{n}f}"


def _ci(d: dict, prefix: str = "") -> str:
    return (f"{d[prefix + 'estimate']:+.2f} ({d[prefix + 'ci_low']:+.2f} to "
            f"{d[prefix + 'ci_high']:+.2f})")


def figure(dump: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, orange, ink, ink2, grid = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"
    regions = dump["regions"]
    titles = {"west_sweden": "West Sweden", "north_malmbanan": "Kiruna / Malmbanan"}
    fig, axes = plt.subplots(1, len(regions), figsize=(9.6, 3.0), sharey=True, squeeze=False)
    xmax = 1.12 * max(c["B1"] for r in regions.values() for c in r["classes"])
    for ax, (name, r) in zip(axes[0], regions.items(), strict=True):
        for i, c in enumerate(r["classes"]):
            yy = len(CLASSES) - 1 - i
            ax.plot([c["own_line"], c["B1"]], [yy, yy], color=grid, lw=1.5, zorder=1)
            ax.plot(c["own_line"], yy, "|", color=ink2, ms=13, mew=2, zorder=2)
            ax.plot(c["B1"], yy + 0.13, "o", color=orange, ms=8.5, mec="white", mew=1.2, zorder=3)
            ax.plot(c["TCN"], yy - 0.13, "o", color=blue, ms=8.5, mec="white", mew=1.2, zorder=4)
            ax.text(c["B1"] + 0.09, yy + 0.13, _r(c["B1"]), va="center", fontsize=8, color=ink)
            ax.text(c["TCN"] + 0.09, yy - 0.13, _r(c["TCN"]), va="center", fontsize=8, color=ink)
            ax.text(0.04, yy - 0.33, f"{c['n']:,} series", fontsize=7.5, color=ink2)
        ax.set_yticks(range(len(CLASSES)), CLASSES[::-1], fontsize=9.5, color=ink)
        ax.set_xlim(0, xmax)
        ax.set_ylim(-0.55, len(CLASSES) - 0.55)
        ax.set_title(titles.get(name, name), fontsize=10.5, loc="left", color=ink)
        ax.set_xlabel("mean absolute error over 2025 (mm)", fontsize=8.5, color=ink2)
        ax.tick_params(length=0, labelsize=8.5, labelcolor=ink2)
        ax.tick_params(axis="y", labelsize=9.5, labelcolor=ink)
        ax.grid(axis="x", color=grid, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#c2c2c2")
    handles = [plt.Line2D([], [], marker="o", ls="", color=orange, ms=8,
                          label="line + season (B1)"),
               plt.Line2D([], [], marker="o", ls="", color=blue, ms=8, label="learned (TCN)"),
               plt.Line2D([], [], marker="|", ls="", color=ink2, ms=12, mew=2,
                          label="scatter around each series' own 2025 line (not a forecast)")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 1.0), ncol=3,
               frameon=False, fontsize=8.5, labelcolor=ink)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _region_section(name: str, r: dict) -> str:
    best = r["comparator"]
    main = [{"model": NAMES[m], "hindcast 2024 (mm)": _r(r["mae_hindcast"][m], 3),
             "test 2025 (mm)": _r(r["mae_test"][m], 3)} for m in MODELS]
    iv = [{"model": NAMES[i["model"]], "coverage": f"{i['coverage']:.1%}",
           "mean width (mm)": _r(i["width_mm"], 1), "interval score": _r(i["interval_score"], 1),
           **{f"coverage, {k}": f"{i[f'coverage_{k}']:.1%}" for k in CLASSES}}
          for i in r["intervals"]]
    cl = [{"class": c["class"], "series": f"{c['n']:,}",
           **{m: _r(c[m]) for m in MODELS}, "own 2025 line": _r(c["own_line"]),
           f"{best} − TCN (95% CI)": _ci(c, "best_minus_TCN_"),
           "S1 rule": c["best_minus_TCN_verdict"]} for c in r["classes"]]
    ld = [{"lead time": c["lead"], "observations": f"{c['n_obs']:,}",
           **{m: _r(c[m]) for m in MODELS}} for c in r["leads"]]
    ro = [{"origin": c["origin"], **{m: _r(c[m]) for m in MODELS}} for c in r["rolling"]]
    sd = [{"seed": c["seed"], "TCN (mm)": _r(c["TCN"], 3),
           f"{best} − TCN (95% CI)": _ci(c, "best_minus_TCN_"),
           "S1 rule": c["best_minus_TCN_verdict"]} for c in r["seeds"]]
    curve = ", ".join(f"{e}: {_r(float(v), 3)}" for e, v in r["epoch_curve"].items())
    mine = ""
    if "without_mine" in r:
        w = r["without_mine"]
        mine = (f"- Without segments within 3 km of the {w['excluded']} ({w['n_series']:,} "
                f"series left): B1 {_r(w['B1'], 3)} mm, TCN {_r(w['TCN'], 3)} mm, "
                f"difference {_ci(w)}: {w['verdict']}.\n")
    return (
        f"## {name}\n\n"
        f"- {r['n_series']:,} segment-tracks in {r['n_blocks']} blocks of 5 km.\n"
        f"- Simple model with the lowest hindcast error: **{NAMES[best]}**.\n"
        f"- Hindcast error by training epochs (mm): {curve}. Chosen: **{r['epochs']}**.\n"
        f"- On the hindcast itself, {best} − TCN was {_ci(r['hindcast_primary'])} mm.\n"
        f"- The TCN is the better of the two on {r['share_TCN_better']:.0%} of segment-tracks.\n"
        f"- Not a forecast: scatter around each series' own 2025 line is "
        f"{_r(r['own_line_2025'], 3)} mm.\n{mine}\n"
        f"### Error (block mean of per-series MAE)\n\n{_md(main)}\n\n"
        f"### By motion class (test, mm)\n\n{_md(cl)}\n\n"
        f"### 90% prediction intervals on 2025\n\n{_md(iv)}\n\n"
        f"### By lead time (test, mm)\n\n{_md(ld)}\n\n"
        f"### Rolling origins: next {fc.ROLLING_DAYS} days (mm)\n\n{_md(ro)}\n\n"
        f"### Each training seed alone\n\n{_md(sd)}\n")


def write_report(release: str = "2020-2025", level: str = "L2B") -> Path:
    """Report and figure from the saved results (no training)."""
    reports = config.repo_root() / "reports"
    dump = json.loads((reports / f"a8_forecast_{release}.json").read_text(encoding="utf-8"))
    fig = reports / "figures" / f"a8_forecast_{release}.png"
    figure(dump, fig)
    regions = dump["regions"]
    head = [{"region": k, "simple model": r["comparator"],
             "its error (mm)": _r(r["mae_test"][r["comparator"]], 3),
             "TCN error (mm)": _r(r["mae_test"]["TCN"], 3),
             "simple − TCN (95% CI)": _ci(r["primary"]), "S1 rule": r["primary"]["verdict"]}
            for k, r in regions.items()]
    h4 = [{"region": k, "B1 error (mm)": _r(r["mae_test"]["B1"], 3),
           "TCN error (mm)": _r(r["mae_test"]["TCN"], 3),
           "B1 − TCN (95% CI)": _ci(r["vs_B1"]), "S1 rule": r["vs_B1"]["verdict"]}
          for k, r in regions.items()]
    out = reports / f"a8_forecast_{release}.md"
    out.write_text(
        f"# A8: forecasting 2025 within the release (H4′) — EGMS {level} {release}\n\n"
        f"Generated {dump['generated']}. Design fixed in PREREGISTRATION.md amendment A8, "
        f"committed before any forecast model was fitted to or scored on these series. Code: "
        f"`src/tjale/dl/forecast.py`. Hardware: {dump['gpu']}; PyTorch {dump['torch']}; "
        f"{dump['n_parameters']:,} parameters.\n\n"
        f"Every model sees only acquisitions before 2025-01-01 and forecasts all of 2025, up to "
        f"11 months ahead. The TCN is one network per region, trained on all its "
        f"segment-tracks. 2024 was used for every choice.\n\n"
        f"## Primary: learned model against the best simple model\n\n"
        f"**Verdict (A8 rule): {dump['verdict_primary']}.** A difference under 0.1 mm is called "
        f"negligible, whatever its CI. Positive means the TCN is better.\n\n{_md(head)}\n\n"
        f"## H4′: linear + seasonal is not beaten by a material margin\n\n"
        f"**Verdict (A8 rule): {dump['verdict_h4']}.**\n\n{_md(h4)}\n\n"
        f"![A8](figures/{fig.name})\n\n"
        + "\n".join(_region_section(k, r) for k, r in regions.items())
        + "\n## Stated limitations\n\n"
          "- One release. EGMS processed 2021–2025 together, so every model benefits from "
          "processing that saw 2025. This is not a test across releases.\n"
          "- Motion classes, lead times, rolling origins and intervals are descriptive. Several "
          "comparisons are shown and none is corrected for multiplicity.\n"
          "- Intervals are calibrated on one earlier year. They carry no coverage guarantee.\n"
          "- Displacements are along the line of sight and are medians over a segment's points.\n"
          "- GPU training need not be bit-identical between runs.\n",
        encoding="utf-8")
    return out


# --------------------------------------------------------------------------- page data


def export_page(regions: list[str], release: str = "2020-2025") -> list[Path]:
    """Files behind docs/forecast: one JSON per region and one binary per track.

    Binary, little-endian, per segment-track in manifest order: float32 × 5 (B1 coefficients a,
    v, c, s and sigma), then int16 in 0.1 mm: every measurement, then the TCN forecast for the
    acquisitions of 2025. The scores in the JSON are computed before rounding."""
    folder = config.repo_root() / "docs" / "forecast" / "data"
    folder.mkdir(parents=True, exist_ok=True)
    dump = json.loads((config.repo_root() / "reports" / f"a8_forecast_{release}.json")
                      .read_text(encoding="utf-8"))
    written = []
    for region in regions:
        z = np.load(arrays_path(region, release))
        s_cal, Y, day = z["cal"], z["Y"], z["day"]
        start = fc._day(fc.TEST)
        tracks = []
        for c in range(len(day)):
            rows = np.flatnonzero(s_cal == c)
            n = int(z["n_dates"][c])
            d = day[c, :n]
            first = int(np.searchsorted(d, start))
            y, tcn = Y[rows][:, :n], z["f_TCN"][rows][:, first:n]
            if not np.isfinite(y).all():
                raise ValueError("the page format has no code for missing values")
            coef = np.column_stack([z["b1"][rows], z["sigma"][rows]]).astype("<f4")
            ints = np.rint(np.hstack([y, tcn]) * 10).astype("<i2")
            product = str(z["product"][rows[0]]).removeprefix("explorer_")
            track = "-".join(product.split("-")[:2])
            name = f"{region}_{track}.bin"
            (folder / name).write_bytes(b"".join(a.tobytes() + b.tobytes()
                                                 for a, b in zip(coef, ints, strict=True)))
            written.append(folder / name)
            inside = np.abs(y[:, first:] - tcn) <= z["h_TCN"][rows][:, first:n]
            tracks.append({
                "track": track, "file": name, "first": first,
                "dates": [str(np.datetime64(int(v), "D")) for v in d],
                "segments": z["segment"][rows].tolist(),
                "cls": "".join({"stable": "s", "trending": "t", "non-linear": "n"}[k]
                               for k in z["cls"][rows]),
                "e_tcn": np.round(z["e_TCN"][rows], 2).tolist(),
                "e_b1": np.round(z["e_B1"][rows], 2).tolist(),
                "inside": inside.sum(axis=1).tolist()})
        r = dump["regions"][region]
        meta = {"region": region, "release": release, "lead_bins": list(fc.LEAD_BINS),
                "q": {m: r["quantiles"][m] for m in ("B1", "TCN")}, "tracks": tracks}
        path = folder / f"{region}.json"
        path.write_text(json.dumps(meta, separators=(",", ":"), ensure_ascii=False),
                        encoding="utf-8")
        written.append(path)
    return written


def run(regions: list[str], release: str = "2020-2025", level: str = "L2B") -> Path:
    compute(regions, release, level)
    export_page(regions, release)
    return write_report(release, level)
