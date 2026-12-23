"""Command-line interface: ``tjale --help``."""

from __future__ import annotations

import json
import os
from collections import Counter
from datetime import date
from pathlib import Path

import typer

from tjale import config
from tjale.io import egms as egms_api

app = typer.Typer(help="Tjäle: EGMS ground-motion screening for Swedish corridors.")
egms_app = typer.Typer(help="EGMS archive API: list, search, download, ingest.")
network_app = typer.Typer(help="Road and rail network.")
explorer_app = typer.Typer(
    help="Stopgap: read EGMS data from the Explorer's map endpoints while the archive is down."
)
app.add_typer(egms_app, name="egms")
app.add_typer(network_app, name="network")
app.add_typer(explorer_app, name="explorer")


def _raw_dir(release: str, level: str) -> Path:
    return config.data_dir() / "raw" / "egms" / release / level


def _interim_dir(release: str, level: str) -> Path:
    return config.data_dir() / "interim" / "egms" / release / level


def _client() -> egms_api.EgmsClient:
    cfg = config.pipeline()["egms"]
    # Token path: EGMS_TOKEN_FILE env var, else the path in config/pipeline.yaml.
    token_file = os.environ.get("EGMS_TOKEN_FILE") or cfg.get("token_file")
    return egms_api.EgmsClient(token_file=token_file, api_base=cfg["api_base"])


# --------------------------------------------------------------------------- releases


@app.command("releases")
def releases_cmd(
    before: str | None = typer.Option(None, help="Only releases public before this ISO date."),
) -> None:
    """Show EGMS release vintages from config/releases.yaml (no network access)."""
    rels = (
        config.releases_public_before(date.fromisoformat(before)) if before else config.releases()
    )
    for r in rels:
        pub = r.published.isoformat() if r.published else "not yet"
        flag = " (approx.)" if r.approx else ""
        typer.echo(f"{r.api_name:10s} {r.label:14s} published {pub}{flag:10s} [{r.status}]")


# --------------------------------------------------------------------------- EGMS


@egms_app.command("list")
def egms_list(what: str = typer.Argument("releases", help=", ".join(egms_api.LIST_ENDPOINTS))):
    """List values the API accepts (needs a CLMS API token)."""
    typer.echo(json.dumps(_client().list(what), indent=2))


@egms_app.command("search")
def egms_search(
    region: str = typer.Option(..., help="Region name from config/regions.yaml."),
    release: str = typer.Option(..., help='Release, e.g. "2019-2023".'),
    level: str = typer.Option("L2B", help="L2A, L2B or L3."),
) -> None:
    """Search products for a region and record them in a manifest (downloads nothing)."""
    reg = config.region(region)
    result = _client().search(levels=[level], releases=[release], bbox=reg.bbox)
    manifest = _raw_dir(release, level) / f"manifest_{region}.json"
    egms_api.write_manifest(manifest, result, {"region": region, "bbox": list(reg.bbox)})
    by_geom = Counter(
        (h.get("direction"), h.get("relativeOrbit")) for h in result.hits
    )
    size = egms_api.human_bytes(result.total_bytes)
    typer.echo(f"{len(result.hits)} products, {size} compressed")
    for (direction, orbit), n in sorted(by_geom.items(), key=lambda kv: str(kv[0])):
        typer.echo(f"  {direction or '?':11s} relative orbit {orbit}: {n} products")
    typer.echo(f"Manifest: {manifest}")


@egms_app.command("download")
def egms_download(
    region: str = typer.Option(...),
    release: str = typer.Option(...),
    level: str = typer.Option("L2B"),
    yes: bool = typer.Option(False, "--yes", help="Skip the size confirmation."),
) -> None:
    """Search again (query ids expire) and download every product for the region."""
    reg = config.region(region)
    client = _client()
    result = client.search(levels=[level], releases=[release], bbox=reg.bbox)
    dest = _raw_dir(release, level)
    egms_api.write_manifest(dest / f"manifest_{region}.json", result, {"region": region})
    size = egms_api.human_bytes(result.total_bytes)
    if not yes and not typer.confirm(f"Download {len(result.hits)} products ({size}) to {dest}?"):
        raise typer.Abort()
    for i, hit in enumerate(result.hits, 1):
        path = client.download(hit, result.query_id, dest)
        typer.echo(f"[{i}/{len(result.hits)}] {path.name}")


@egms_app.command("ingest")
def egms_ingest(
    release: str = typer.Option(...),
    level: str = typer.Option("L2B"),
    region: str | None = typer.Option(
        None, help="Use this region's search manifest. Omit for files downloaded by hand."
    ),
) -> None:
    """Convert downloaded products to Parquet point and series tables.

    With --region, products come from the API search manifest. Without it, every .zip/.csv
    in data/raw/egms/<release>/<level>/ is ingested (e.g. files saved from the Explorer),
    and track metadata is read from the file name.
    """
    from tjale.io.egms_ingest import ingest_product

    raw = _raw_dir(release, level)
    out = _interim_dir(release, level)
    if region:
        manifest = egms_api.read_manifest(raw / f"manifest_{region}.json")
        jobs = [(raw / h["filename"], h) for h in manifest["hits"]]
    else:
        files = sorted([*raw.glob("*.zip"), *raw.glob("*.csv")])
        if not files:
            typer.echo(f"No .zip or .csv files in {raw}")
            raise typer.Exit(1)
        jobs = [(f, None) for f in files]
    for archive, hit in jobs:
        if not archive.exists():
            typer.echo(f"skip (not downloaded): {archive.name}")
            continue
        for res in ingest_product(archive, out, release, hit):
            typer.echo(f"{res.product_id}: {res.n_points} points, {res.n_dates} dates")


# --------------------------------------------------------------------------- explorer


@explorer_app.command("fetch")
def explorer_fetch(
    region: str = typer.Option(...),
    buffer: float = typer.Option(200.0, help="Series for points this close to a corridor (m)."),
    event_radius: float = typer.Option(3000.0, help="...and this close to an event (m)."),
    index_only: bool = typer.Option(False, help="Only list points from tiles; no series."),
    yes: bool = typer.Option(False, "--yes", help="Skip the confirmation."),
) -> None:
    """L2B points in a region from the Explorer: index all, fetch series near corridors."""
    import json
    from datetime import UTC, datetime

    import geopandas as gpd
    import polars as pl

    from tjale.io import egms_explorer as ex
    from tjale.io.egms_ingest import split_wide

    release, level = "2020-2025", "L2B"
    reg = config.region(region)
    bbox = tuple(reg.bbox)
    client = ex.ExplorerClient(config.data_dir() / "raw" / "egms_explorer")
    entries = ex.datasets_covering(client.catalogue(), bbox, "CALIBRATED (Level 2B)")
    typer.echo(f"{len(entries)} L2B layers may cover {region}; indexing from tiles ...")

    frames = []
    for entry in entries:
        idx = ex.index_points(client, entry["name"], bbox)
        typer.echo(f"  {entry['name']}: {idx.height} points")
        if idx.height:
            frames.append(idx)
    if not frames:
        typer.echo("No points found.")
        raise typer.Exit(1)
    index = pl.concat(frames)
    out_dir = config.data_dir() / "interim" / "egms_explorer"
    out_dir.mkdir(parents=True, exist_ok=True)
    index.write_parquet(out_dir / f"{region}_index.parquet")

    # Points near corridors or events get their full series.
    crs = config.metric_crs()
    pts = gpd.GeoDataFrame(
        index.select("explorer_id", "dataset").to_pandas(),
        geometry=gpd.points_from_xy(index["lon"].to_numpy(), index["lat"].to_numpy()),
        crs="EPSG:4326",
    ).to_crs(crs)
    net = gpd.read_parquet(config.data_dir() / "raw" / "network" / f"osm_{region}.parquet")
    zones = [net.to_crs(crs).geometry.buffer(buffer).union_all()]
    for ev in config.events().values():
        if ev.get("region") == region:
            centre = gpd.GeoSeries(gpd.points_from_xy([ev["lon"]], [ev["lat"]]), crs="EPSG:4326")
            zones.append(centre.to_crs(crs).buffer(event_radius).iloc[0])
    zone = gpd.GeoSeries(zones, crs=crs).union_all()
    pts["selected"] = pts.within(zone)
    sel = pts[pts["selected"]]
    by_ds = sel.groupby("dataset")["explorer_id"].apply(list).to_dict()
    n_sel = int(pts["selected"].sum())
    hours = n_sel / 30 / 3600
    typer.echo(f"{index.height} points indexed; {n_sel} within {buffer:.0f} m of corridors or "
               f"{event_radius:.0f} m of events (~{hours:.1f} h at ~30 points/s)")
    if index_only:
        return
    if not yes and not typer.confirm("Fetch attributes and series for these points?"):
        raise typer.Abort()

    interim = _interim_dir(release, level)
    (interim / "points").mkdir(parents=True, exist_ok=True)
    (interim / "series").mkdir(parents=True, exist_ok=True)
    summary = []
    for entry in entries:
        ids = by_ds.get(entry["name"], [])
        if not ids:
            continue
        wide = ex.fetch_wide(client, entry["name"], ids)
        product_id = f"explorer_{entry['name']}_{region}"
        meta = ex.dataset_meta(entry) | {"release": release, "productType": "explorer-stopgap"}
        points, series = split_wide(wide, release, product_id, meta)
        points.write_parquet(interim / "points" / f"{product_id}.parquet")
        series.write_parquet(interim / "series" / f"{product_id}.parquet")
        n_dates = series["date"].n_unique()
        summary.append({"dataset": entry["name"], "points": points.height, "dates": n_dates})
        typer.echo(f"{product_id}: {points.height} points, {n_dates} dates")

    manifest = {
        "source": "EGMS Explorer map endpoints (undocumented; provisional stopgap)",
        "base_url": ex.BASE_URL,
        "retrieved_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "region": region, "bbox": bbox, "release_label": release, "level": level,
        "corridor_buffer_m": buffer, "event_radius_m": event_radius,
        "indexed_points": index.height, "fetched": summary,
        "attribution": "Copernicus EGMS, (c) European Union, Copernicus Land Monitoring Service",
    }
    (out_dir / f"manifest_{region}.json").write_text(json.dumps(manifest, indent=2))
    manifest_path = out_dir / f"manifest_{region}.json"
    typer.echo(f"Requests made: {client.n_requests}. Manifest: {manifest_path}")


# --------------------------------------------------------------------------- baselines


@app.command("s1")
def s1_cmd(
    region: str = typer.Option(...),
    release: str = typer.Option("2020-2025"),
    level: str = typer.Option("L2B"),
) -> None:
    """Pre-registered check S1: held-out 2025 fit of baselines B0, B1, B2."""
    from tjale.s1 import run

    typer.echo(f"Report: {run(region, release, level)}")


@app.command("h5")
def h5_cmd(release: str = typer.Option("2020-2025"), level: str = typer.Option("L2B")) -> None:
    """Stenungsund E6 case study (amendment A5): ranks over time, figure and report."""
    from tjale.h5 import run

    typer.echo(f"Report: {run(release, level)}")


@app.command("detect")
def detect_cmd(
    region: list[str] = typer.Option(..., help="Repeat for several regions."),  # noqa: B008
    release: str = typer.Option("2020-2025"),
    level: str = typer.Option("L2B"),
) -> None:
    """Pre-registered detector benchmark and H1 (amendment A4)."""
    from tjale.h1 import run

    typer.echo(f"Report: {run(region, release, level)}")


@app.command("lookahead")
def lookahead_cmd(
    region: list[str] = typer.Option(..., help="Repeat for several regions."),  # noqa: B008
    release: str = typer.Option("2020-2025"),
    level: str = typer.Option("L2B"),
) -> None:
    """A6 check: H1 false-alarm rates with stable points chosen from pre-2024 data only."""
    from tjale.h1 import lookahead

    typer.echo(f"Report: {lookahead(region, release, level)}")


@app.command("h3")
def h3_cmd(
    region: list[str] = typer.Option(..., help="Repeat for several regions."),  # noqa: B008
    release: str = typer.Option("2020-2025"),
    level: str = typer.Option("L2B"),
) -> None:
    """H3′ (amendment A6): do alerts on one track agree with an overlapping track?"""
    from tjale.h3 import run

    typer.echo(f"Report: {run(region, release, level)}")


@app.command("d5")
def d5_cmd(
    region: list[str] = typer.Option(..., help="Repeat for several regions."),  # noqa: B008
    release: str = typer.Option("2020-2025"),
    level: str = typer.Option("L2B"),
) -> None:
    """D5 learned detector (PyTorch TCN) against D1/D2 on the A4 benchmark (amendment A6)."""
    from tjale.dl.report import run

    typer.echo(f"Report: {run(region, release, level)}")


@app.command("a7")
def a7_cmd(
    region: list[str] = typer.Option(..., help="Repeat for several regions."),  # noqa: B008
    release: str = typer.Option("2020-2025"),
    level: str = typer.Option("L2B"),
) -> None:
    """A7 robustness of D5: time-forward holdout, unseen change shapes, 2-of-n, seeds."""
    from tjale.dl.a7_report import run

    typer.echo(f"Report: {run(region, release, level)}")


@app.command("forecast")
def forecast_cmd(
    region: list[str] = typer.Option(  # noqa: B008
        ["west_sweden", "north_malmbanan"], help="Repeat for several regions."),
    release: str = typer.Option("2020-2025"),
    level: str = typer.Option("L2B"),
    report_only: bool = typer.Option(False, help="Rewrite the report from saved results."),
) -> None:
    """H4′ (amendment A8): forecast 2025 with simple and learned models. Needs the dl extra."""
    from tjale.dl import forecast_report

    if report_only:
        typer.echo(f"Report: {forecast_report.write_report(release, level)}")
    else:
        typer.echo(f"Report: {forecast_report.run(region, release, level)}")


@app.command("export-model")
def export_model_cmd(
    region: list[str] = typer.Option(..., help="Repeat for several regions."),  # noqa: B008
    release: str = typer.Option("2020-2025"),
    level: str = typer.Option("L2B"),
) -> None:
    """Train D5 on a region and save the weights and model card that the API serves."""
    from tjale.dl.serve import export_model

    for r in region:
        typer.echo(f"Model: {export_model(r, release, level)}")


@app.command("export")
def export_cmd(
    region: list[str] = typer.Option(..., help="Repeat for several regions."),  # noqa: B008
    release: str = typer.Option("2020-2025"),
) -> None:
    """Screening layer per region: GeoParquet (data/processed) and GeoJSON (docs/map)."""
    from tjale.screening import export

    for r in region:
        res = export(r, release)
        typer.echo(f"{r}: {res['n']} segments, {res['confirmed']} confirmed by two "
                   f"same-direction tracks -> {res['parquet'].name}, {res['geojson'].name}")


@app.command("serve")
def serve_cmd(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Serve the screening layer and the D5 detector over HTTP (needs the api extra)."""
    import uvicorn

    uvicorn.run("tjale.api:app", host=host, port=port)


@app.command("run-all")
def run_all_cmd(
    region: list[str] = typer.Option(  # noqa: B008
        ["west_sweden", "north_malmbanan"], help="Regions to process."),
    fetch: bool = typer.Option(False, help="Also fetch network, weather and EGMS series "
                               "(about an hour per region)."),
    d5: bool = typer.Option(True, help="Train and evaluate D5, A7 and A8 (needs the dl extra)."),
) -> None:
    """Reproduce every report from the fetched data with one command."""
    from tjale import h1, h3, h5, s1, screening
    from tjale.audit_report import run_audit

    for r in region:
        if fetch:
            network_fetch(region=r)
            segments_cmd(region=r, length=100.0, dedup=60.0)
            meteo_cmd(region=r)
            explorer_fetch(region=r, buffer=50.0, event_radius=1000.0, index_only=False,
                           yes=True)
        typer.echo(f"audit: {run_audit(r, '2020-2025', 'L2B')}")
        typer.echo(f"S1: {s1.run(r)}")
    typer.echo(f"H1: {h1.run(region)}")
    typer.echo(f"look-ahead: {h1.lookahead(region)}")
    typer.echo(f"H3': {h3.run(region)}")
    if d5:
        from tjale.dl.report import run as d5_run

        typer.echo(f"D5: {d5_run(region)}")
        from tjale.dl.a7_report import run as a7_run

        typer.echo(f"A7: {a7_run(region)}")
        from tjale.dl.forecast_report import run as a8_run

        typer.echo(f"A8: {a8_run(region)}")
    if "west_sweden" in region:
        typer.echo(f"H5: {h5.run()}")
    for r in region:
        typer.echo(f"export: {screening.export(r)['geojson']}")


# --------------------------------------------------------------------------- segments


@app.command("segments")
def segments_cmd(
    region: str = typer.Option(...),
    length: float = typer.Option(100.0, help="Segment length in metres."),
    dedup: float = typer.Option(60.0, help="Parallel ways closer than this are one corridor."),
) -> None:
    """Build reference lines and chainage segments from the region's network."""
    import geopandas as gpd

    from tjale.segments import cut_segments, reference_lines

    net = gpd.read_parquet(config.data_dir() / "raw" / "network" / f"osm_{region}.parquet")
    lines = reference_lines(net, dedup_m=dedup)
    segs = cut_segments(lines, length_m=length)
    out = config.data_dir() / "interim" / "segments"
    out.mkdir(parents=True, exist_ok=True)
    lines.to_parquet(out / f"{region}_lines.parquet")
    segs.to_parquet(out / f"{region}_seg{int(length)}.parquet")
    summary = lines.groupby(["kind", "corridor"])["length_m"].agg(["count", "sum"])
    summary["sum"] = (summary["sum"] / 1000).round(1)
    typer.echo(summary.rename(columns={"count": "lines", "sum": "km"}).to_string())
    typer.echo(f"{len(segs)} segments of {length:.0f} m -> {out}")


# --------------------------------------------------------------------------- meteo


@app.command("meteo")
def meteo_cmd(region: str = typer.Option(...)) -> None:
    """Fetch SMHI temperature, precipitation and snow depth near a region; degree-days."""
    import polars as pl

    from tjale.io import smhi
    from tjale.meteo import degree_days, season_summary

    cfg = config.pipeline()["meteo"]
    reg = config.region(region)
    lon = (reg.bbox[0] + reg.bbox[2]) / 2
    lat = (reg.bbox[1] + reg.bbox[3]) / 2
    cover_from, cover_to = cfg["cover_from"], cfg["cover_to"]
    chosen, daily = [], []
    for param in cfg["params"]:
        near = smhi.nearest_stations(
            smhi.stations(param), lon, lat, cfg["stations_per_param"], cover_from, cover_to
        )
        chosen.append(near)
        for sid, name, dist in near.select("station_id", "name", "dist_km").iter_rows():
            series = smhi.station_series(param, sid)
            daily.append(series)
            typer.echo(f"param {param}: {name} ({sid}), {dist:.1f} km, {series.height} days")
    out = config.data_dir() / "interim" / "meteo"
    out.mkdir(parents=True, exist_ok=True)
    stations_tbl, daily_tbl = pl.concat(chosen), pl.concat(daily)
    stations_tbl.write_parquet(out / f"{region}_stations.parquet")
    daily_tbl.write_parquet(out / f"{region}_daily.parquet")
    temp = (
        daily_tbl.filter(pl.col("variable") == "t_mean_c")
        .select("station_id", "date", pl.col("value").alias("t_mean_c"))
    )
    dd = degree_days(
        temp,
        frost_season_start_month=cfg["frost_season_start_month"],
        thaw_season_start_month=cfg["thaw_season_start_month"],
        max_fill_days=cfg["max_fill_days"],
    )
    dd.write_parquet(out / f"{region}_degree_days.parquet")
    summary = season_summary(dd.filter(pl.col("frost_season") >= 2014))
    with pl.Config(tbl_rows=40, tbl_hide_dataframe_shape=True):
        typer.echo(summary)
    typer.echo(f"Saved to {out}")


# --------------------------------------------------------------------------- audit


@app.command("audit")
def audit_cmd(
    region: str = typer.Option(...),
    release: str = typer.Option(...),
    level: str = typer.Option("L2B"),
) -> None:
    """Data audit: acquisition calendar, winter gaps, revisit, corridor density, event area."""
    from tjale.audit_report import run_audit

    typer.echo(f"Report: {run_audit(region, release, level)}")


# --------------------------------------------------------------------------- network


@network_app.command("fetch")
def network_fetch(region: str = typer.Option(...)) -> None:
    """Fetch rail and major-road centrelines from OpenStreetMap (ODbL) for a region."""
    from tjale.io.network import fetch_osm_network

    cfg = config.pipeline()["network"]
    reg = config.region(region)
    gdf = fetch_osm_network(
        reg.bbox,
        rail=cfg["rail"],
        road=cfg["road"],
        exclude_rail_service=cfg.get("exclude_rail_service"),
        overpass_urls=cfg["overpass_urls"],
        metric_crs=config.metric_crs(),
    )
    out = config.data_dir() / "raw" / "network" / f"osm_{region}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_parquet(out)
    km = gdf.assign(km=gdf.length / 1000).groupby("kind")["km"].sum().round(1).to_dict()
    typer.echo(f"{len(gdf)} ways; km by kind: {km}")
    typer.echo(f"Saved: {out}")


if __name__ == "__main__":
    app()
