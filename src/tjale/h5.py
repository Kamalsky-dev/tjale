"""H5: Stenungsund E6 case study (PREREGISTRATION.md, amendment A5). Descriptive only."""

from __future__ import annotations

import warnings
from datetime import date, timedelta

import geopandas as gpd
import numpy as np
import polars as pl
from pyproj import Transformer

from tjale import config
from tjale.baselines import design, fit_masked, to_matrix, years_since_t0
from tjale.detect import BLOCK_M, group_rows, median_series, robust_sigma
from tjale.segments import assign_points

REGION = "west_sweden"
EVENT = "stenungsund_e6_2023"
EVENT_ZONE = [f"E 6#0/{i:05d}" for i in range(131, 137)]
FAILURE = date(2023, 9, 23)
LAST_PREREG_CUT = date(2023, 9, 22)
RECENT_DAYS = 182


def cut_dates(end: date = date(2025, 11, 1)) -> list[date]:
    out, d = [], date(2022, 6, 1)
    while d <= end:
        out.append(d)
        d = date(d.year + (d.month == 12), d.month % 12 + 1, 1)
    return sorted(set(out) | {LAST_PREREG_CUT})


def load(release: str = "2020-2025", level: str = "L2B", region: str = REGION):
    base = config.data_dir() / "interim" / "egms" / release / level
    min_lon, min_lat, max_lon, max_lat = config.region(region).bbox
    pts = pl.read_parquet(base / "points" / "*.parquet").filter(
        pl.col("lon").is_between(min_lon, max_lon) & pl.col("lat").is_between(min_lat, max_lat)
        & (pl.col("temporal_coherence") >= 0.6)
    )
    to_m = Transformer.from_crs("EPSG:4326", config.metric_crs(), always_xy=True)
    x, y = to_m.transform(pts["lon"].to_numpy(), pts["lat"].to_numpy())
    pts = pts.with_columns(pl.Series("x", x), pl.Series("y", y))
    lines = gpd.read_parquet(config.data_dir() / "interim" / "segments" / f"{region}_lines.parquet")
    gdf = gpd.GeoDataFrame(geometry=gpd.points_from_xy(x, y), crs=config.metric_crs())
    asg = assign_points(gdf.to_crs(lines.crs), lines, buffer_m=50.0, length_m=100.0)
    seg = np.full(pts.height, None, dtype=object)
    seg[asg.index.to_numpy()] = asg["segment_id"].to_numpy()
    pts = pts.with_columns(pl.Series("segment_id", seg.tolist(), dtype=pl.Utf8))
    series = pl.scan_parquet(base / "series" / "*.parquet").filter(
        pl.col("product_id").is_in(pts["product_id"].unique().to_list())
    ).collect()
    return pts, series


def segment_track_scores(pts: pl.DataFrame, series: pl.DataFrame, cuts: list[date]
                         ) -> pl.DataFrame:
    """Rows: product_id, segment_id, x, y, cut, v (median velocity), z_recent."""
    rows = []
    corridor = pts.filter(pl.col("segment_id").is_not_null())
    for product_id in sorted(corridor["product_id"].unique().to_list()):
        sp = corridor.filter(pl.col("product_id") == product_id)
        pm = to_matrix(series, product_id, sp["pid"].to_list())
        attrs = pl.DataFrame({"pid": pm.pids}).join(sp.select("pid", "segment_id", "x", "y"),
                                                    on="pid", how="left")
        groups = group_rows(attrs["segment_id"].to_numpy())
        keys = sorted(groups)
        xs, ys = attrs["x"].to_numpy(), attrs["y"].to_numpy()
        cx = np.array([xs[groups[k]].mean() for k in keys])
        cy = np.array([ys[groups[k]].mean() for k in keys])
        dates = np.array(pm.dates)
        t = years_since_t0(pm.dates)
        X = design("B1", t)
        M = ~np.isnan(pm.Y)
        for cut in cuts:
            upto = dates <= cut
            if upto.sum() < 20:
                continue
            beta = fit_masked(X, pm.Y, M & upto[None, :])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                v = np.array([np.nanmedian(beta[groups[k], 1]) for k in keys])
            z_recent = np.full(len(keys), np.nan)
            train = dates <= cut - timedelta(days=RECENT_DAYS)
            window = upto & ~train
            if train.sum() >= 20 and window.sum() >= 3:
                bt = fit_masked(X, pm.Y, M & train[None, :])
                R = median_series(pm.Y - bt @ X.T, groups, keys)
                sig = robust_sigma(R[:, train])
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    zw = R[:, window] / sig[:, None]
                    ok = np.isfinite(zw).sum(axis=1) >= 3
                    z_recent = np.where(ok, np.nanmean(zw, axis=1), np.nan)
            rows.append(pl.DataFrame({
                "product_id": product_id, "segment_id": keys, "x": cx, "y": cy, "cut": cut,
                "v": v, "z_recent": z_recent,
            }))
        print(f"  {product_id}: {len(keys)} segment-tracks scored", flush=True)
    return pl.concat(rows)


def segment_ranks(st: pl.DataFrame) -> pl.DataFrame:
    """A5 scores per segment and cut, and percentile ranks (100 = highest)."""
    blk = ((pl.col("x") // BLOCK_M).cast(pl.Int64).cast(pl.Utf8) + "_"
           + (pl.col("y") // BLOCK_M).cast(pl.Int64).cast(pl.Utf8))
    st = st.with_columns(blk.alias("block")).with_columns(
        (pl.col("v") - pl.col("v").median().over(["product_id", "block", "cut"]))
        .abs().alias("S_v_track"),
        pl.col("z_recent").abs().alias("S_r_track"),
    )
    seg = st.group_by(["segment_id", "cut"]).agg(
        pl.col("S_v_track").max().alias("S_v"), pl.col("S_r_track").max().alias("S_r"),
        pl.len().alias("n_tracks"),
    )

    def pct(col: str) -> pl.Expr:
        s = pl.col(col)
        return pl.when(s.is_null()).then(None).otherwise(
            100.0 * s.rank("max").over("cut") / s.count().over("cut")
        ).alias(f"pct_{col}")

    return seg.with_columns(pct("S_v"), pct("S_r"))


def event_summary(ranks: pl.DataFrame) -> pl.DataFrame:
    ev = ranks.filter(pl.col("segment_id").is_in(EVENT_ZONE))
    n = ranks.group_by("cut").agg(pl.col("S_v").count().alias("n_segments"))
    out = ev.group_by("cut").agg(
        pl.col("pct_S_v").max().alias("best_pct_S_v"),
        pl.col("pct_S_v").median().alias("median_pct_S_v"),
        pl.col("pct_S_r").max().alias("best_pct_S_r"),
        pl.col("pct_S_r").median().alias("median_pct_S_r"),
        pl.col("segment_id").sort_by("pct_S_v", descending=True).first().alias("best_seg_S_v"),
        pl.len().alias("n_event_segments"),
    ).join(n, on="cut").sort("cut")
    return out.with_columns(
        (pl.col("cut") <= LAST_PREREG_CUT).alias("pre_failure"),
        *[(pl.col(f"best_pct_{s}") >= 100 - k).alias(f"top{k}_{s}")
          for s in ("S_v", "S_r") for k in (1, 5)],
    )


# --------------------------------------------------------------------------- figure + report

INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
BLUE, ORANGE, RED, MID = "#257de0", "#f47230", "#ec4647", "#c8c8c8"


def _point_velocity_anomaly(pts: pl.DataFrame, series: pl.DataFrame, cut: date,
                            x0: float, y0: float, radius: float) -> pl.DataFrame:
    """B1 velocity (data ≤ cut) per point near the event, minus its track's 5 km block median."""
    near = pts.filter(((pl.col("x") - x0) ** 2 + (pl.col("y") - y0) ** 2) <= radius**2)
    out = []
    for product_id in sorted(near["product_id"].unique().to_list()):
        block_pts = pts.filter((pl.col("product_id") == product_id)
                               & ((pl.col("x") // BLOCK_M) == x0 // BLOCK_M)
                               & ((pl.col("y") // BLOCK_M) == y0 // BLOCK_M))
        near_ids = near.filter(pl.col("product_id") == product_id)["pid"].to_list()
        block_ids = set(block_pts["pid"].to_list())
        pm = to_matrix(series, product_id, sorted(block_ids | set(near_ids)))
        upto = np.array(pm.dates) <= cut
        beta = fit_masked(design("B1", years_since_t0(pm.dates)), pm.Y,
                          ~np.isnan(pm.Y) & upto[None, :])
        v = pl.DataFrame({"pid": pm.pids, "v": beta[:, 1]})
        med = float(v.filter(pl.col("pid").is_in(list(block_ids)))["v"].median())
        sel = near.filter(pl.col("product_id") == product_id).select("pid", "x", "y")
        out.append(sel.join(v, on="pid").with_columns((pl.col("v") - med).alias("v_anom"),
                                                      pl.lit(product_id).alias("product_id")))
    return pl.concat(out)


def _gap_broken(dates: list[date], values: np.ndarray, max_gap_days: int = 60):
    xs, ys = [], []
    for i, (d, v) in enumerate(zip(dates, values, strict=True)):
        if i and (d - dates[i - 1]).days > max_gap_days:
            xs.append(d - timedelta(days=1))
            ys.append(np.nan)
        xs.append(d)
        ys.append(v)
    return xs, ys


def make_figure(pts, series, summary: pl.DataFrame, st: pl.DataFrame, path) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    ev = config.events()[EVENT]
    to_m = Transformer.from_crs("EPSG:4326", config.metric_crs(), always_xy=True)
    x0, y0 = to_m.transform(ev["lon"], ev["lat"])
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
    fig = plt.figure(figsize=(14, 7.6), dpi=150)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.45], hspace=0.42, wspace=0.16)

    # A: map of point velocity anomalies up to the day before the failure.
    ax = fig.add_subplot(gs[:, 0])
    pv = _point_velocity_anomaly(pts, series, LAST_PREREG_CUT, x0, y0, 900.0)
    cmap = LinearSegmentedColormap.from_list("div", [RED, MID, BLUE])
    sc = ax.scatter(pv["x"] - x0, pv["y"] - y0, c=pv["v_anom"], s=4, cmap=cmap,
                    norm=TwoSlopeNorm(0, -10, 10), linewidths=0, rasterized=True)
    segs = gpd.read_parquet(config.data_dir() / "interim" / "segments"
                            / f"{REGION}_seg100.parquet")
    segs = segs.cx[x0 - 900:x0 + 900, y0 - 900:y0 + 900]
    for _, r in segs.iterrows():
        xs, ys = r.geometry.xy
        inzone = r["segment_id"] in EVENT_ZONE
        ax.plot(np.array(xs) - x0, np.array(ys) - y0, color=INK if inzone else INK2,
                lw=3.0 if inzone else 0.8, solid_capstyle="round", zorder=3)
    s135 = segs[segs["segment_id"] == "E 6#0/00135"].geometry.iloc[0].centroid
    ax.annotate("E6 segment 135", (s135.x - x0, s135.y - y0), xytext=(380, 330),
                textcoords="data", fontsize=8.5, color=INK, ha="left",
                arrowprops={"arrowstyle": "-", "color": INK, "lw": 0.8})
    ax.add_patch(plt.Circle((0, 0), 100, fill=False, ls="--", lw=0.9, color=INK))
    ax.text(0, 118, "100 m: 13 points", ha="center", fontsize=8, color=INK)
    ax.set_xlim(-900, 900)
    ax.set_ylim(-900, 900)
    ax.set_aspect("equal")
    ax.set_xlabel("east of event point (m)")
    ax.set_ylabel("north of event point (m)")
    ax.set_title("A  Point velocity anomaly, data up to 22 Sep 2023\n"
                 "all 5 tracks overlaid (LOS); thick line = event zone (E6 131–136)",
                 loc="left", fontsize=9.5)
    cb = fig.colorbar(sc, ax=ax, orientation="horizontal", shrink=0.8, pad=0.1,
                      extend="both", aspect=35)
    cb.set_label("LOS velocity minus the track's 5 km median (mm/yr)\n"
                 "negative = away from satellite", fontsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    # B: percentile rank of the best-ranked event-zone segment over time.
    ax = fig.add_subplot(gs[0, 1])
    cuts = summary["cut"].to_list()
    ax.axvspan(FAILURE, max(cuts) + timedelta(days=15), color="#f3f3f3", zorder=0)
    ax.text(FAILURE + timedelta(days=12), 3, "after failure (context only)", fontsize=8,
            color=INK2, va="bottom")
    for yv, lab in ((86, "chance level for best of 6 (≈86)"), (99, "top 1%")):
        ax.axhline(yv, color=INK2, lw=0.8, ls=(0, (1, 2)), zorder=1)
        ax.text(cuts[0], yv - 2.0, lab, fontsize=7.5, color=INK2, va="top", zorder=4,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0, "alpha": 0.9})
    ax.plot(cuts, summary["best_pct_S_v"], color=BLUE, lw=2, marker="o", ms=3, zorder=3)
    ax.plot(cuts, summary["best_pct_S_r"], color=ORANGE, lw=2, ls="--", marker="o", ms=3,
            zorder=3)
    ax.axvline(FAILURE, color=INK, lw=1)
    ax.text(FAILURE - timedelta(days=8), 3, "failure 23 Sep 2023", ha="right",
            fontsize=8, color=INK)
    last = summary.row(-1, named=True)
    ax.text(cuts[-1] + timedelta(days=20), last["best_pct_S_v"], "velocity anomaly S_v",
            fontsize=8, va="center", color=INK)
    ax.text(cuts[-1] + timedelta(days=20), last["best_pct_S_r"], "recent departure S_r",
            fontsize=8, va="center", color=INK)
    ax.set_ylim(0, 104)
    ax.set_xlim(cuts[0] - timedelta(days=15), cuts[-1] + timedelta(days=15))
    ax.set_ylabel("percentile among 1,857\ncorridor segments (100 = top)")
    ax.set_title("B  Rank of the best-ranked event-zone segment, by data cut date",
                 loc="left", fontsize=9.5)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    # C: displacement of the one track that carries segment 135.
    ax = fig.add_subplot(gs[1, 1], sharex=None)
    prod = next(p for p in sorted(st["product_id"].unique().to_list()) if "D21-066" in p)
    seg_pts = pts.filter((pl.col("product_id") == prod)
                         & (pl.col("segment_id") == "E 6#0/00135"))["pid"].to_list()
    block = pts.filter((pl.col("product_id") == prod) & pl.col("segment_id").is_not_null()
                       & ((pl.col("x") // BLOCK_M) == x0 // BLOCK_M)
                       & ((pl.col("y") // BLOCK_M) == y0 // BLOCK_M))["pid"].to_list()
    pm = to_matrix(series, prod, block)
    in_seg = np.isin(pm.pids, seg_pts)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        seg_med = np.nanmedian(pm.Y[in_seg], axis=0)
        ref_med = np.nanmedian(pm.Y[~in_seg], axis=0)
    for vals, color, lab in ((ref_med, INK2, "other corridor points,\nsame track, 5 km block"),
                             (seg_med, BLUE, f"E6 segment 135\n({in_seg.sum()} points)")):
        xs, ys = _gap_broken(pm.dates, vals)
        ax.plot(xs, ys, color=color, lw=2 if color == BLUE else 1.4)
        ax.text(pm.dates[-1] + timedelta(days=20), vals[-1], lab, fontsize=8, va="center",
                color=INK)
    ax.axvline(FAILURE, color=INK, lw=1)
    ax.set_xlim(ax.get_xlim()[0], mdates.date2num(cuts[-1] + timedelta(days=15)))
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    ax.set_ylabel("LOS displacement (mm)")
    ax.set_title("C  Displacement on track D21-066 (descending), median of points; "
                 "lines break at winter gaps", loc="left", fontsize=9.5)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.text(0.01, 0.005,
             "EGMS L2B 2025 release read via the EGMS Explorer (provisional). Pseudo-vintage: "
             "series cut at each date, but scatterer selection and referencing used data to "
             "2025, and scatterers destroyed by the slide are missing (survivorship).",
             fontsize=7.5, color=INK2)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return {"n_points_seg135": int(in_seg.sum()), "n_points_map": pv.height}


def run(release: str = "2020-2025", level: str = "L2B"):
    pts, series = load(release, level)
    cuts = cut_dates()
    st = segment_track_scores(pts, series, cuts)
    ranks = segment_ranks(st)
    summary = event_summary(ranks)
    reports = config.repo_root() / "reports"
    (reports / "figures").mkdir(parents=True, exist_ok=True)
    fig_path = reports / "figures" / "h5_stenungsund.png"
    info = make_figure(pts, series, summary, st, fig_path)

    pre = summary.filter(pl.col("pre_failure"))
    top = ranks.filter(pl.col("cut") == LAST_PREREG_CUT).sort("S_v", descending=True).head(20)
    cols = ["cut", "best_pct_S_v", "median_pct_S_v", "best_pct_S_r", "median_pct_S_r",
            "best_seg_S_v", "n_event_segments", "n_segments"]

    def md(df: pl.DataFrame) -> str:
        lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
        for r in df.iter_rows():
            lines.append("| " + " | ".join(f"{v:.1f}" if isinstance(v, float) else str(v)
                                           for v in r) + " |")
        return "\n".join(lines)

    out = reports / "h5_stenungsund.md"
    out.write_text(
        "# H5: Stenungsund E6 landslide (23 Sep 2023), descriptive case study\n\n"
        f"Generated {datetime_now()}. Definitions fixed in PREREGISTRATION.md amendment A5 "
        "(committed before any score was computed).\n\n"
        "![Stenungsund](figures/h5_stenungsund.png)\n\n"
        "## What it shows\n\n"
        f"- Only {pre['n_event_segments'][0]} of the 6 event-zone segments have a track with "
        "at least 3 surviving scatterers. Point density within 100 m of the event point is "
        "about a tenth of that beyond 300 m: ground destroyed by the slide holds no "
        "scatterers in this processing.\n"
        "- **Velocity anomaly (S_v):** the best-ranked event-zone segment (E6 segment 135) "
        "is in the top 1% at every cut from June 2022, about 15 months before the failure. "
        f"Its percentile is {pre['best_pct_S_v'].min():.1f}–{pre['best_pct_S_v'].max():.1f}.\n"
        f"  - It rests on {info['n_points_seg135']} points of one descending track (D21-066) "
        "at about −16 mm/yr LOS relative to the track's 5 km median.\n"
        "  - The anomaly is present in the first window (2021–May 2022) and continues after "
        "the failure. It is a persistent local motion, not an acceleration before the event.\n"
        "  - The top 1% at the failure date is otherwise almost entirely E45 segments in "
        "the Göta älv valley, where clay settlement is widespread.\n"
        "- **Recent departure (S_r):** no consistent signal. Its best event-zone percentile "
        f"ranges {pre['best_pct_S_r'].drop_nulls().min():.0f}–"
        f"{pre['best_pct_S_r'].drop_nulls().max():.0f}, around the 86 expected by chance for "
        "the best of 6.\n\n"
        "## What it does not show\n\n"
        "- It does not show that the failure was predictable. Points on the failed ground are "
        "missing (survivorship), and selection and referencing used data up to 2025 "
        "(look-ahead).\n"
        "- One event, one track: this is a case study, not a statistical result.\n"
        "- A vintage-honest version needs a release that was public before 23 Sep 2023.\n\n"
        f"## Event-zone ranks by cut date (pre-failure cuts)\n\n{md(pre.select(cols))}\n\n"
        f"## Top 20 segments by S_v at the last pre-failure cut (2023-09-22)\n\n"
        f"{md(top.select('segment_id', 'S_v', 'n_tracks', 'pct_S_v'))}\n",
        encoding="utf-8",
    )
    return out


def datetime_now() -> str:
    from datetime import datetime

    return f"{datetime.now():%Y-%m-%d %H:%M}"
