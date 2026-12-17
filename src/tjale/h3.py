"""H3′: cross-track agreement of alerts (PREREGISTRATION.md, H3′ and amendment A6).

While only one EGMS release is available, two overlapping tracks of the same orbit
direction are the closest thing to an independent second look at the same ground: other
acquisition times, other incidence angle, separate processing of the stack. If an alert
reflects real ground motion, the other track should tend to see it too.

* Primary: D2 (B1) alarms on the uninjected presumed-stable series of the A4 benchmark, at
  each region's A4 operating threshold. These are the "false alarms" of H1.
* Secondary: the top 5% of each track's velocity anomaly S_v (A5 definition, all corridor
  segment-tracks, full release), with the same sign on both tracks.
* Descriptive: a 2-of-n confirmation rule as an alarm filter, with the same injected change
  on every track of a segment.
"""

from __future__ import annotations

import warnings
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import numpy as np
import polars as pl

from tjale import config
from tjale import detect as dt

TOP_SHARE = 0.05
N_PERM = 1000
SV_CUT = date(2026, 1, 1)  # after the last acquisition: the full release


# --------------------------------------------------------------------------- statistics


@dataclass
class AlertTable:
    """One row per segment-track."""

    product: np.ndarray
    segment: np.ndarray
    direction: np.ndarray
    kind: np.ndarray
    block: np.ndarray
    alert: np.ndarray  # bool
    sign: np.ndarray | None = None  # ±1 where it matters
    value: np.ndarray | None = None  # score, for rank correlation

    def subset(self, rows: np.ndarray) -> AlertTable:
        def s(a):
            return None if a is None else a[rows]

        return AlertTable(self.product[rows], self.segment[rows], self.direction[rows],
                          self.kind[rows], self.block[rows], self.alert[rows],
                          s(self.sign), s(self.value))


def ordered_pairs(tab: AlertTable, same_direction: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """(i, j) for every ordered pair of rows on the same segment from different products,
    with the same (or, if ``same_direction`` is False, the opposite) orbit direction."""
    by_seg: dict[str, list[int]] = defaultdict(list)
    for r, s in enumerate(tab.segment):
        by_seg[s].append(r)
    ii, jj = [], []
    for rows in by_seg.values():
        for a in rows:
            for b in rows:
                if a == b or tab.product[a] == tab.product[b]:
                    continue
                if (tab.direction[a] == tab.direction[b]) == same_direction:
                    ii.append(a)
                    jj.append(b)
    return np.array(ii, dtype=int), np.array(jj, dtype=int)


def agreement(alert: np.ndarray, i: np.ndarray, j: np.ndarray,
              sign: np.ndarray | None = None) -> float:
    """Share of alerted rows (over ordered pairs) whose partner is also alerted (same sign)."""
    hit = alert[i] & alert[j]
    if sign is not None:
        hit &= sign[i] == sign[j]
    n = alert[i].sum()
    return float(hit.sum() / n) if n else float("nan")


def permutation_test(tab: AlertTable, i: np.ndarray, j: np.ndarray, strata: np.ndarray,
                     n_perm: int = N_PERM, seed: int = 0) -> dict[str, float]:
    """Shuffle alerts (with their signs) among rows of the same product and stratum.

    Only rows that are in at least one pair take part. One-sided p-value for agreement
    at least as high as observed.
    """
    obs = agreement(tab.alert, i, j, tab.sign)
    rows = np.unique(np.concatenate([i, j]))
    group = np.full(len(tab.alert), -1)
    keys = np.array([f"{tab.product[r]}|{strata[r]}" for r in rows])
    _, inv = np.unique(keys, return_inverse=True)
    group[rows] = inv
    g = group[rows]
    base = rows[np.argsort(g, kind="stable")]
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for p in range(n_perm):
        src = rows[np.lexsort((rng.random(len(rows)), g))]
        a = tab.alert.copy()
        a[base] = tab.alert[src]
        s = None
        if tab.sign is not None:
            s = tab.sign.copy()
            s[base] = tab.sign[src]
        null[p] = agreement(a, i, j, s)
    return {"agreement": obs, "null_mean": float(np.nanmean(null)),
            "null_p95": float(np.nanpercentile(null, 95)),
            "ratio": obs / float(np.nanmean(null)),
            "p": float((1 + (null >= obs - 1e-12).sum()) / (n_perm + 1)),
            "n_rows": int(len(rows)), "n_alerts": int(tab.alert[rows].sum()),
            "n_pairs": int(len(i)), "null": null}


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    ra = np.argsort(np.argsort(a[ok])).astype(float)
    rb = np.argsort(np.argsort(b[ok])).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


# --------------------------------------------------------------------------- alert tables


def block_id(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.array([f"{int(a // dt.BLOCK_M)}_{int(b // dt.BLOCK_M)}" for a, b in
                     zip(x, y, strict=True)])


def d2_alert_table(tracks: list[dt.SegTrack]) -> tuple[AlertTable, dict]:
    """Clean-series D2 (B1) alarms at the A4 operating threshold."""
    from tjale.h1 import pool

    p = pool(tracks, "B1", "D2")
    op = dt.operating_point(p, dt.H_GRID["D2"], dt.RECALL)
    i_h = int(np.flatnonzero(dt.H_GRID["D2"] == op["h"])[0])
    kind = {f"{st.product_id}|{k}": kd for st in tracks
            for k, kd in zip(st.keys, st.kinds, strict=True)}
    prod = np.array([k.split("|", 1)[0] for k in p.keys])
    seg = np.array([k.split("|", 1)[1] for k in p.keys])
    tab = AlertTable(prod, seg, np.array([direction(q) for q in prod]),
                     np.array([kind[k] for k in p.keys]), p.block, p.alarms[:, i_h] > 0)
    return tab, op


def direction(product_id: str) -> str:
    return product_id.removeprefix("explorer_")[0]


def sv_alert_table(region: str, release: str = "2020-2025", level: str = "L2B") -> AlertTable:
    """Top 5% of |S_v| per track (A5 velocity anomaly on the full release), with signs."""
    import geopandas as gpd

    from tjale import h5

    pts, series = h5.load(release, level, region=region)
    st = h5.segment_track_scores(pts, series, [SV_CUT])
    st = st.with_columns(
        pl.Series("block", block_id(st["x"].to_numpy(), st["y"].to_numpy()))
    ).with_columns(
        (pl.col("v") - pl.col("v").median().over(["product_id", "block"])).alias("s")
    ).filter(pl.col("s").is_not_nan())
    st = st.with_columns(
        (pl.col("s").abs() >= pl.col("s").abs().quantile(1 - TOP_SHARE).over("product_id"))
        .alias("alert")
    )
    lines = gpd.read_parquet(config.data_dir() / "interim" / "segments" / f"{region}_lines.parquet")
    kind_of = dict(zip(lines["line_id"], lines["kind"], strict=True))
    prod = st["product_id"].to_numpy()
    s = st["s"].to_numpy()
    return AlertTable(prod, st["segment_id"].to_numpy(), np.array([direction(q) for q in prod]),
                      np.array([kind_of[k.rsplit("/", 1)[0]] for k in st["segment_id"]]),
                      st["block"].to_numpy(), st["alert"].to_numpy(), np.sign(s), s)


# --------------------------------------------------------------------------- confirmation rule


def _units(tracks: list[dt.SegTrack], model: str) -> tuple[dict, list]:
    per, members = {}, defaultdict(list)
    for st in tracks:
        R = st.R[model]
        mon = st.mon
        sigma = dt.robust_sigma(R[:, ~mon])
        valid = ~np.isnan(sigma) & (np.isfinite(R[:, mon]).sum(axis=1) >= 3)
        mon_dates = [d for d in st.dates if d >= dt.SPLIT]
        per[st.product_id] = {"st": st, "Rm": R[:, mon], "sig": sigma, "mon_dates": mon_dates,
                              "tm": st.years[mon]}
        for r in np.flatnonzero(valid):
            members[(st.keys[r], st.direction)].append((st.product_id, int(r)))
    units = sorted(u for u, m in members.items() if len(m) >= 2)
    return per, [(u, members[u]) for u in units]


def confirmation(tracks: list[dt.SegTrack], model: str = "B1", detector: str = "D2",
                 seed: int = 0) -> dict[int, dt.Pooled]:
    """Pooled results per rule k (alarm when ≥ k same-direction tracks alarm), k = 1, 2.

    Unit: one 100 m segment seen by ≥ 2 qualifying tracks of one orbit direction. Every
    member track gets the same LOS change Δv·(t − t0) from a common date t0, drawn per
    unit among the members' monitoring dates that leave ≥ 180 days on every member.
    """
    from tjale.baselines import years_since_t0

    per, units = _units(tracks, model)
    rng = np.random.default_rng(seed)
    t0_date = {}
    for u, mem in units:
        last = min(per[p]["mon_dates"][-1] for p, _ in mem)
        cand = sorted({d for p, _ in mem for d in per[p]["mon_dates"]
                       if (last - d).days >= dt.MIN_TAIL_DAYS})
        t0_date[u] = cand[int(rng.integers(len(cand)))]

    kind = "z2" if detector == "D1" else "cusum"
    h = dt.H_GRID[detector]
    H = len(h)
    # per (product, row): clean alarm flag (H,), detection flags per dv (H,), detection day
    clean, det, day = {}, {dv: {} for dv in dt.DV}, {}
    rows_by_product = defaultdict(list)
    for u, mem in units:
        for p, r in mem:
            rows_by_product[p].append((r, u))
    for p, lst in rows_by_product.items():
        d = per[p]
        rows = np.array([r for r, _ in lst])
        t0d = [t0_date[u] for _, u in lst]
        md = np.array(d["mon_dates"], dtype="datetime64[D]")
        t0_idx = np.searchsorted(md, np.array(t0d, dtype="datetime64[D]"))
        t0_year = years_since_t0(t0d)
        Rm, sig = d["Rm"][rows], d["sig"][rows][:, None]
        a, _ = dt.run_detector(kind, Rm / sig, h)
        ramp = np.clip(d["tm"][None, :] - t0_year[:, None], 0.0, None)
        for n, (r, u) in enumerate(lst):
            clean[(p, r, u)] = a[n] > 0
        for dv in dt.DV:
            _, first = dt.run_detector(kind, (Rm + dv * ramp) / sig, h, t0_idx=t0_idx)
            for n, (r, u) in enumerate(lst):
                det[dv][(p, r, u)] = first[n] >= 0
                if dv == dt.DV_PRIMARY:
                    days = (md[np.clip(first[n], 0, None)]
                            - np.datetime64(t0d[n], "D")).astype(float)
                    day[(p, r, u)] = np.where(first[n] >= 0, days, np.nan)

    out = {}
    keys = np.array([f"{u[0]}|{u[1]}" for u, _ in units])
    xs = np.array([np.mean([per[p]["st"].x[r] for p, r in m]) for _, m in units])
    ys = np.array([np.mean([per[p]["st"].y[r] for p, r in m]) for _, m in units])
    exp = np.array([dt.SEG_KM * np.mean([per[p]["st"].monitoring_years for p, _ in m])
                    for _, m in units])
    for k in (1, 2):
        alarms = np.zeros((len(units), H), dtype=np.int32)
        detected = {dv: np.zeros((len(units), H), dtype=bool) for dv in dt.DV}
        delay = np.full((len(units), H), np.nan)
        for n, (u, mem) in enumerate(units):
            ids = [(p, r, u) for p, r in mem]
            alarms[n] = np.sum([clean[i] for i in ids], axis=0) >= k
            for dv in dt.DV:
                detected[dv][n] = np.sum([det[dv][i] for i in ids], axis=0) >= k
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                dd = np.sort(np.array([day[i] for i in ids]), axis=0)  # NaN sort last
            delay[n] = dd[k - 1]
        out[k] = dt.Pooled(keys, block_id(xs, ys), exp, alarms, detected, delay)
    return out


# --------------------------------------------------------------------------- report


def md_table(rows: list[dict]) -> str:
    cols = list(rows[0])
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(f"{v:.3g}" if isinstance(v, float) else str(v)
                                       for v in r.values()) + " |")
    return "\n".join(lines)


def test_rows(label: str, tab: AlertTable) -> tuple[list[dict], dict]:
    """Primary (kind strata), sensitivity (kind × block) and opposite-direction context."""
    rows, nulls = [], {}
    i, j = ordered_pairs(tab, same_direction=True)
    for name, strata in (("same direction; shuffle within track × kind", tab.kind),
                         ("same direction; shuffle within track × kind × 5 km block",
                          np.char.add(tab.kind.astype(str), tab.block.astype(str)))):
        r = permutation_test(tab, i, j, strata)
        nulls[name] = r.pop("null")
        rows.append({"alerts": label, "test": name, **r})
    io, jo = ordered_pairs(tab, same_direction=False)
    nosign = AlertTable(tab.product, tab.segment, tab.direction, tab.kind, tab.block, tab.alert)
    r = permutation_test(nosign, io, jo, tab.kind)
    r.pop("null")
    rows.append({"alerts": label, "test": "opposite direction, no sign (context)", **r})
    return rows, nulls


def figure(results: dict, path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(results), figsize=(4.2 * len(results), 3.2), squeeze=False)
    for ax, (title, (obs, null)) in zip(axes[0], results.items(), strict=True):
        ax.hist(null, bins=30, color="#c8c8c8", edgecolor="white")
        ax.axvline(obs, color="#257de0", lw=2)
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_xlabel("share of alerts also alerted on the other track", fontsize=8)
        ax.tick_params(labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.annotate("observed", (obs, ax.get_ylim()[1] * 0.9), color="#257de0", fontsize=8,
                    xytext=(4, 0), textcoords="offset points")
    axes[0][0].set_ylabel("permutations", fontsize=8)
    fig.suptitle("H3′ cross-track agreement against 1,000 shuffles (grey)", fontsize=10,
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(regions: list[str], release: str = "2020-2025", level: str = "L2B") -> Path:
    from tjale.h1 import build_segtracks

    sections, primary, fig_data = [], [], {}
    for region in regions:
        print(f"{region}: building segment-track series (B1)", flush=True)
        tracks, info = build_segtracks(region, release, level, models=("B1",))
        tab, op = d2_alert_table(tracks)
        rows_d2, nulls = test_rows("D2 alarms (clean series)", tab)
        primary.append({"region": region, "p": rows_d2[0]["p"]})
        fig_data[f"{region}: D2 alarms"] = (rows_d2[0]["agreement"],
                                             nulls[rows_d2[0]["test"]])
        print(f"  D2: agreement {rows_d2[0]['agreement']:.3f}, p = {rows_d2[0]['p']:.4f}",
              flush=True)

        print(f"{region}: velocity anomalies S_v", flush=True)
        sv = sv_alert_table(region, release, level)
        rows_sv, nulls_sv = test_rows("S_v top 5%, same sign", sv)
        fig_data[f"{region}: S_v top 5%"] = (rows_sv[0]["agreement"],
                                              nulls_sv[rows_sv[0]["test"]])
        i, j = ordered_pairs(sv, same_direction=True)
        keep = i < j
        rho = spearman(sv.value[i[keep]], sv.value[j[keep]])

        print(f"{region}: 2-of-n confirmation rule", flush=True)
        conf = confirmation(tracks)
        ops = []
        for k, label in ((1, "any track (1 of n)"), (2, "2 of n tracks")):
            o = dt.operating_point(conf[k], dt.H_GRID["D2"], dt.RECALL)
            ops.append({"rule": label, **o})
        boot = dt.paired_bootstrap(conf[1], conf[2], dt.RECALL)
        diff = ops[0]["fa_100km_yr"] - ops[1]["fa_100km_yr"]

        sections.append(
            f"## {region}\n\n"
            f"- Qualifying presumed-stable segment-tracks: {info['segment_tracks']:,}. A4 "
            f"operating threshold for B1/D2: h = {op['h']:.3g} (recall {op['recall']:.3f}, "
            f"{op['fa_100km_yr']:.3g} alarms per 100 track-km-yr).\n"
            f"- Alerted (any clean-series alarm in monitoring): {int(tab.alert.sum()):,} of "
            f"{len(tab.alert):,} segment-tracks.\n\n"
            f"### H3′ tests\n\n{md_table(rows_d2 + rows_sv)}\n\n"
            f"- `agreement`: share of alerted segment-tracks whose partner track is also "
            f"alerted (over ordered pairs). `ratio`: agreement ÷ mean under the shuffle.\n"
            f"- Rank correlation (Spearman) of S_v between same-direction tracks on the same "
            f"segment: **{rho:.2f}** over {int(keep.sum()):,} pairs (descriptive).\n\n"
            f"### Confirmation rule as an alarm filter (descriptive)\n\n"
            f"Units: segments seen by ≥ 2 qualifying tracks of one orbit direction "
            f"({len(conf[1].keys):,}). Every member track gets the same change from a common "
            f"date. Rates are per 100 km of corridor per year (not track-km). Timing between "
            f"tracks is ignored.\n\n{md_table(ops)}\n\n"
            f"FA(any) − FA(2 of n) = {diff:.3g} per 100 km-yr, 95% CI [{boot['ci_low']:.3g}, "
            f"{boot['ci_high']:.3g}] ({boot['n_blocks']} blocks).\n"
        )

    if all(r["p"] < 0.05 for r in primary):
        verdict = "supported: agreement above chance in both regions"
    elif all(r["p"] >= 0.05 for r in primary):
        verdict = "not supported in either region"
    else:
        verdict = "mixed: above chance in " + ", ".join(r["region"] for r in primary
                                                         if r["p"] < 0.05) + " only"
    fig_path = config.repo_root() / "reports" / "figures" / f"h3_cross_track_{release}.png"
    figure(fig_data, fig_path)
    out = config.repo_root() / "reports" / f"h3_cross_track_{release}.md"
    out.write_text(
        f"# H3′: cross-track agreement — EGMS {level} {release}\n\n"
        f"Generated {datetime.now():%Y-%m-%d %H:%M}. Design fixed in PREREGISTRATION.md "
        f"amendment A6 (committed before this analysis was run).\n\n"
        f"**Primary verdict (D2 alarms, same direction, shuffle within track × kind, "
        f"one-sided p < 0.05 in each region): {verdict}.**\n\n"
        f"![H3′](figures/{fig_path.name})\n\n"
        + "\n".join(sections)
        + "\n## How to read this\n\n"
        "- Agreement above chance means some alarms are spatially coherent signal seen by "
        "two independent acquisition geometries: real ground motion on ground the A4 filter "
        "called stable, or an artefact shared by both tracks' processing. Agreement at "
        "chance means the alarms are specific to one track, so a confirmation rule removes "
        "them cheaply.\n"
        "- Same-direction tracks differ in incidence angle (by up to about 20% in LOS "
        "sensitivity), which the injections in the confirmation rule ignore.\n",
        encoding="utf-8",
    )
    return out
