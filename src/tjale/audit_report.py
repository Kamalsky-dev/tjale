"""Write the Day-1 data audit for one region and release: figures + a Markdown report."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import polars as pl  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from tjale import audit, config  # noqa: E402

# Chart ink and colours (reference palette: light surface).
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES_1, NEUTRAL = "#257de0", "#efefef"
# Diverging: subsidence (negative LOS velocity) red, uplift blue, grey midpoint.
VELOCITY_CMAP = LinearSegmentedColormap.from_list("los_velocity", ["#ec4647", NEUTRAL, "#1757ac"])
S1B_FAILURE = date(2021, 12, 23)


def _style(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


@dataclass
class AuditInputs:
    points: pl.DataFrame
    series: pl.DataFrame
    network: gpd.GeoDataFrame | None
    notes: list[str] = field(default_factory=list)


def load_inputs(region: str, release: str, level: str = "L2B") -> AuditInputs:
    base = config.data_dir() / "interim" / "egms" / release / level
    p_files = sorted((base / "points").glob("*.parquet"))
    s_files = sorted((base / "series").glob("*.parquet"))
    if not p_files:
        raise FileNotFoundError(f"No ingested EGMS points under {base}. Run `tjale egms ingest`.")
    reg = config.region(region)
    all_points = pl.concat([pl.read_parquet(f) for f in p_files], how="diagonal")
    points = audit.in_bbox(all_points, reg.bbox)
    keep = points.select("product_id", "pid")
    series = pl.concat([pl.read_parquet(f) for f in s_files]).join(
        keep, on=["product_id", "pid"], how="semi"
    )
    net_path = config.data_dir() / "raw" / "network" / f"osm_{region}.parquet"
    network = gpd.read_parquet(net_path) if net_path.exists() else None
    notes = [] if network is not None else [f"No network file at {net_path}."]
    return AuditInputs(points=points, series=series, network=network, notes=notes)


def _product_label(points: pl.DataFrame, product_id: str) -> str:
    row = points.filter(pl.col("product_id") == product_id).head(1)
    direction = row["egms_direction"][0] if "egms_direction" in row.columns else None
    orbit = row["egms_relativeOrbit"][0] if "egms_relativeOrbit" in row.columns else None
    parts = [str(direction)[:4] if direction else None, f"T{orbit}" if orbit else None]
    tag = " ".join(p for p in parts if p)
    short = product_id if len(product_id) <= 28 else product_id[:25] + "..."
    return f"{short} ({tag})" if tag else short


def figure_timeline(cal: pl.DataFrame, points: pl.DataFrame, gaps: dict, path: Path) -> None:
    products = cal["product_id"].unique(maintain_order=True).to_list()
    fig, ax = plt.subplots(figsize=(10, 0.45 * len(products) + 1.6))
    for i, pid in enumerate(products):
        for g in gaps[pid].iter_rows(named=True):
            ax.axvspan(g["last_before"], g["first_after"], ymin=0, ymax=1, color=NEUTRAL, zorder=0)
        dates = cal.filter(pl.col("product_id") == pid)["date"].to_list()
        ax.scatter(dates, [i] * len(dates), s=9, color=SERIES_1, linewidths=0, zorder=2)
    ax.axvline(S1B_FAILURE, color=INK_2, linestyle="--", linewidth=1)
    ax.text(S1B_FAILURE, len(products) - 0.4, " Sentinel-1B fails", color=INK_2, fontsize=8)
    ax.set_yticks(range(len(products)), [_product_label(points, p) for p in products], fontsize=8)
    ax.set_ylim(-0.7, len(products) - 0.2)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    _style(ax)
    ax.set_title(
        "Acquisitions per EGMS product (grey: gaps longer than the threshold)",
        loc="left", fontsize=10, color=INK,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def figure_revisit(cal: pl.DataFrame, path: Path) -> None:
    iv = (
        cal.select("product_id", "date").unique().sort(["product_id", "date"])
        .with_columns(pl.col("date").diff().over("product_id").dt.total_days().alias("days"))
        .drop_nulls("days")
    )
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.scatter(iv["date"].to_list(), iv["days"].to_list(), s=9, color=SERIES_1, linewidths=0)
    ax.set_yscale("log")
    ax.set_yticks([6, 12, 24, 48, 96, 192], ["6", "12", "24", "48", "96", "192"])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.axvline(S1B_FAILURE, color=INK_2, linestyle="--", linewidth=1)
    ax.set_ylabel("days since previous acquisition", color=INK_2, fontsize=8)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    _style(ax)
    ax.set_title("Revisit interval (all products)", loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def figure_map(
    pts: gpd.GeoDataFrame, network: gpd.GeoDataFrame | None, event: dict | None, path: Path
) -> None:
    fig, ax = plt.subplots(figsize=(8, 8))
    if network is not None:
        roads, rails = network[network.kind == "road"], network[network.kind == "rail"]
        roads.plot(ax=ax, color=AXIS, linewidth=1.2, label="major road (OSM)", zorder=1)
        rails.plot(ax=ax, color=INK_2, linewidth=1.0, linestyle="--", label="railway (OSM)",
                   zorder=1)
    vcol = "mean_velocity" if "mean_velocity" in pts.columns else None
    if vcol:
        sc = ax.scatter(pts.geometry.x, pts.geometry.y, c=pts[vcol], cmap=VELOCITY_CMAP,
                        vmin=-10, vmax=10, s=3, linewidths=0, zorder=2)
        cb = fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.02)
        cb.set_label("mean LOS velocity (mm/yr); negative = away from satellite",
                     color=INK_2, fontsize=8)
        cb.ax.tick_params(labelsize=8, colors=INK_2)
    else:
        ax.scatter(pts.geometry.x, pts.geometry.y, s=3, color=SERIES_1, linewidths=0, zorder=2)
    if event:
        ev = gpd.GeoSeries(gpd.points_from_xy([event["lon"]], [event["lat"]]), crs="EPSG:4326")
        ev = ev.to_crs(pts.crs).iloc[0]
        ax.scatter([ev.x], [ev.y], marker="*", s=220, color=INK, edgecolors="white", zorder=3)
        ax.annotate(" Stenungsund E6, 23 Sep 2023", (ev.x, ev.y), fontsize=8, color=INK)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.spines[:].set_visible(False)
    if network is not None:
        ax.legend(loc="lower left", fontsize=8, frameon=False)
    ax.set_title("EGMS measurement points and corridors (SWEREF99 TM)", loc="left",
                 fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def _md_table(df: pl.DataFrame) -> str:
    cols = df.columns
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.iter_rows():
        lines.append("| " + " | ".join("" if v is None else str(v) for v in row) + " |")
    return "\n".join(lines)


def run_audit(region: str, release: str, level: str = "L2B", out_dir: Path | None = None) -> Path:
    cfg = config.pipeline()["audit"]
    out_dir = out_dir or config.repo_root() / "reports"
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    inp = load_inputs(region, release, level)
    cal = audit.acquisition_calendar(inp.series)

    gap_tables, revisit_tables = {}, {}
    for pid in cal["product_id"].unique(maintain_order=True).to_list():
        dates = cal.filter(pl.col("product_id") == pid)["date"].to_list()
        gap_tables[pid] = audit.find_gaps(dates, cfg["gap_min_days"])
        revisit_tables[pid] = audit.revisit_summary(dates)

    tag = f"{region}_{release}_{level}"
    figure_timeline(cal, inp.points, gap_tables, fig_dir / f"audit_{tag}_timeline.png")
    figure_revisit(cal, fig_dir / f"audit_{tag}_revisit.png")

    pts = audit.points_to_gdf(inp.points, config.metric_crs())
    event = next(
        (e for e in config.events().values() if e.get("region") == region), None
    )
    figure_map(pts, inp.network, event, fig_dir / f"audit_{tag}_map.png")

    lines = [
        f"# Data audit: {region}, EGMS {level} {release}",
        "",
        f"Generated {datetime.now():%Y-%m-%d %H:%M}.",
        "",
        f"- Points in region: **{inp.points.height:,}** across "
        f"**{cal['product_id'].n_unique()}** products",
        f"- Observations: **{inp.series.height:,}**",
        *[f"- Note: {n}" for n in inp.notes],
        "",
        f"![timeline](figures/audit_{tag}_timeline.png)",
        "",
        f"![revisit](figures/audit_{tag}_revisit.png)",
        "",
        "## Gaps per product",
        "",
    ]
    all_gaps = pl.concat(
        [g.with_columns(pl.lit(pid).alias("product_id")) for pid, g in gap_tables.items()]
    )
    winter = all_gaps.filter(pl.col("is_winter"))
    lines += [
        f"Gaps longer than {cfg['gap_min_days']} days: **{all_gaps.height}**, of which "
        f"**{winter.height}** are mostly in Dec–Mar.",
        "",
        _md_table(all_gaps.select("product_id", "last_before", "first_after", "days",
                                  "winter_fraction")) if all_gaps.height else "_No gaps._",
        "",
        "## Revisit per year (first product shown; see figure for all)",
        "",
        _md_table(next(iter(revisit_tables.values()))),
        "",
        f"![map](figures/audit_{tag}_map.png)",
        "",
    ]
    if inp.network is not None:
        dens = pl.concat(
            [audit.corridor_density(pts, inp.network, b) for b in cfg["corridor_buffers_m"]]
        )
        lines += ["## Points along corridors", "", _md_table(dens), "",
                  "Way length sums OSM ways, so dual carriageways count twice.", ""]
    if event:
        lines += ["## Around the Stenungsund E6 landslide (23 Sep 2023)", ""]
        rows = []
        for radius in (250, 500, 1000, event.get("focus_radius_m", 3000)):
            near = audit.points_near(pts, event["lon"], event["lat"], radius)
            by_dir = (
                near.groupby("egms_direction").size().to_dict()
                if "egms_direction" in near.columns else {}
            )
            rows.append({"radius_m": radius, "n_points": len(near), "by_direction": str(by_dir)})
        lines += [_md_table(pl.DataFrame(rows)), ""]
        public = config.releases_public_before(date(2023, 9, 23))
        lines += [
            "Releases public before the landslide: "
            + ", ".join(f"{r.api_name}{' (date approx.)' if r.approx else ''}" for r in public)
            + ". A vintage-honest lead-time test needs one of these (archived; on request).",
            "",
        ]
    report = out_dir / f"audit_{tag}.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    return report
