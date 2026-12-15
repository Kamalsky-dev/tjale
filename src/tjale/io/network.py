"""Road and rail centrelines for a region.

Phase 1 uses OpenStreetMap through the Overpass API (open, no account). Trafikverket's
NVDB is the authoritative Swedish source and can replace this later behind the same
output schema: ``osm_id, kind ('rail'|'road'), cls, ref, name, geometry`` in EPSG:3006.

Road and rail data © OpenStreetMap contributors, ODbL.
"""

from __future__ import annotations

import time
from typing import Any

import geopandas as gpd
import requests
from shapely.geometry import LineString

USER_AGENT = "tjale-research/0.1 (corridor network fetch)"


def overpass_query(
    bbox: tuple[float, float, float, float], rail: list[str], road: list[str], timeout_s: int = 180
) -> str:
    """Overpass QL for rail and major-road ways in a bbox (min_lon, min_lat, max_lon, max_lat)."""
    w, s, e, n = bbox
    box = f"{s},{w},{n},{e}"
    rail_re = "|".join(rail)
    road_re = "|".join(road)
    return (
        f"[out:json][timeout:{timeout_s}];\n"
        "(\n"
        f'  way["railway"~"^({rail_re})$"]({box});\n'
        f'  way["highway"~"^({road_re})$"]({box});\n'
        ");\n"
        "out tags geom;"
    )


def elements_to_frame(
    elements: list[dict[str, Any]], exclude_rail_service: list[str] | None = None
) -> gpd.GeoDataFrame:
    """Convert Overpass ``way`` elements (with inline geometry) to a GeoDataFrame in WGS84."""
    exclude = set(exclude_rail_service or [])
    rows = []
    for el in elements:
        if el.get("type") != "way" or len(el.get("geometry") or []) < 2:
            continue
        tags = el.get("tags", {})
        if "railway" in tags:
            if tags.get("service") in exclude:
                continue
            kind, cls = "rail", tags["railway"]
        elif "highway" in tags:
            kind, cls = "road", tags["highway"]
        else:
            continue
        rows.append(
            {
                "osm_id": int(el["id"]),
                "kind": kind,
                "cls": cls,
                "ref": tags.get("ref"),
                "name": tags.get("name"),
                "geometry": LineString([(p["lon"], p["lat"]) for p in el["geometry"]]),
            }
        )
    columns = ["osm_id", "kind", "cls", "ref", "name", "geometry"]
    return gpd.GeoDataFrame(rows, columns=columns, geometry="geometry", crs="EPSG:4326")


def _post_with_retries(urls: list[str], query: str, attempts_per_url: int = 2) -> dict[str, Any]:
    """Overpass servers are often busy (429/502/504): back off, then try the next mirror."""
    errors = []
    for url in urls:
        for attempt in range(attempts_per_url):
            try:
                resp = requests.post(
                    url, data={"data": query}, headers={"User-Agent": USER_AGENT}, timeout=300
                )
                if resp.status_code == 200:
                    return resp.json()
                errors.append(f"{url}: HTTP {resp.status_code}")
            except requests.RequestException as exc:
                errors.append(f"{url}: {exc.__class__.__name__}")
            time.sleep(10 * (attempt + 1))
    raise RuntimeError("All Overpass endpoints failed: " + "; ".join(errors))


def fetch_osm_network(
    bbox: tuple[float, float, float, float],
    rail: list[str],
    road: list[str],
    exclude_rail_service: list[str] | None = None,
    overpass_urls: list[str] | None = None,
    metric_crs: str = "EPSG:3006",
) -> gpd.GeoDataFrame:
    urls = overpass_urls or ["https://overpass-api.de/api/interpreter"]
    payload = _post_with_retries(urls, overpass_query(bbox, rail, road))
    frame = elements_to_frame(payload.get("elements", []), exclude_rail_service)
    return frame.to_crs(metric_crs)
