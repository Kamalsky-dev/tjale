"""Stopgap reader for the EGMS Explorer's map data, for use while the archive download is down.

**Provisional route.** It uses the endpoints the public EGMS Explorer
(https://egms.land.copernicus.eu) calls to draw its map and plots. They are undocumented,
need no login, and may change without notice. Data: Copernicus EGMS, © European Union,
Copernicus Land Monitoring Service. Replace with the official product files
(``tjale.io.egms``) once the archive works again; this module is for small study areas only,
and it is polite on purpose (request spacing, on-disk cache, no parallelism).

What the Explorer serves (checked 2026-12-15):

* ``/egms-datasets.json``: catalogue; one entry per map layer, e.g. ``D21-066-L2B-2025-release``.
  Only the latest release (labelled 2020-2025) is present.
* ``/object-layer/<dataset>/<lod>/<y>/<x>/<z>``: "NG3d" binary tiles. A quadtree over a
  local east/north plane (z is 0). Chunks used here:
  ``cntr`` (3 x f64 tile centre), ``vtx `` (n x 3 f32 offsets from the centre),
  ``ipid`` (n x u64 big-endian point id), ``prop`` (n x f32 mean velocity),
  ``ENUb`` (per child: index, east/north/up basis, centre, half-sizes; index -1 = this tile).
  Children repeat their parent's points, so a tile without children holds all its points.
* ``/insar-api/<dataset>/separate``: POST a JSON list of point ids, get every product attribute
  (same names as the official CSV) and the displacement series. About 30 points/s.

Coordinates: geodetic lat/lon placed on a sphere of radius 128 units (+ height / 50 000 m),
axes x = east at lon 90, y = north pole, z = lon 0. Checked against returned lat/lon:
0.08 m median, 0.35 m max error.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import struct
import time
import zlib
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl
import requests

BASE_URL = "https://egms.land.copernicus.eu"
USER_AGENT = "tjale-research/0.1 (small-area stopgap; contact via project repository)"
SPHERE_RADIUS = 128.0  # units at height 0
METRES_PER_UNIT = 50_000.0
CHILD_SLOTS = 4  # quadtree; child k sits at (y + k // 2, x + k % 2), y grows north


# --------------------------------------------------------------------------- geometry


def lonlat_to_ngv(lon, lat, height_m=0.0) -> np.ndarray:
    lon, lat = np.radians(np.asarray(lon, float)), np.radians(np.asarray(lat, float))
    r = SPHERE_RADIUS + np.asarray(height_m, float) / METRES_PER_UNIT
    return np.stack(
        [r * np.cos(lat) * np.sin(lon), r * np.sin(lat), r * np.cos(lat) * np.cos(lon)], axis=-1
    )


def ngv_to_lonlat(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    return np.degrees(np.arctan2(x, z)), np.degrees(np.arctan2(y, np.hypot(x, z)))


# --------------------------------------------------------------------------- tiles


def parse_ng3d(blob: bytes) -> dict[str, list[bytes]]:
    """Split an NG3d container into its chunks (``tag -> [payload, ...]``)."""
    if blob[:4] == b"NG3d" and blob[8:12] == b"dcmp":
        blob = zlib.decompressobj(31).decompress(blob[16:])
    elif blob[:2] == b"\x1f\x8b":
        blob = gzip.decompress(blob)
    if blob[:4] != b"NG3d":
        raise ValueError("not an NG3d tile")
    chunks: dict[str, list[bytes]] = {}
    off = 8
    while off + 8 <= len(blob):
        tag = blob[off : off + 4].decode("latin1")
        (n,) = struct.unpack(">I", blob[off + 4 : off + 8])
        chunks.setdefault(tag, []).append(blob[off + 8 : off + 8 + n])
        off += 8 + n
    return chunks


@dataclass
class ChildBox:
    index: int
    east: np.ndarray
    north: np.ndarray
    centre: np.ndarray
    half_east: float
    half_north: float


@dataclass
class Tile:
    lod: int
    y: int
    x: int
    ids: np.ndarray  # uint64
    xyz: np.ndarray  # (n, 3) absolute
    velocity: np.ndarray  # mean velocity, mm/yr
    children: list[ChildBox] = field(default_factory=list)

    @property
    def lonlat(self) -> tuple[np.ndarray, np.ndarray]:
        return ngv_to_lonlat(self.xyz)


def decode_tile(blob: bytes, lod: int, y: int, x: int) -> Tile:
    ch = parse_ng3d(blob)
    centre = np.array(struct.unpack("<3d", ch["cntr"][0]))
    xyz = np.frombuffer(ch["vtx "][0], "<f4").reshape(-1, 3).astype(float) + centre
    ids = np.frombuffer(ch["ipid"][0], ">u8").astype(np.uint64)
    if "prop" in ch:
        vel = np.frombuffer(ch["prop"][0], "<f4").astype(float)
    else:
        vel = np.full(len(ids), np.nan)
    children = []
    for raw in ch.get("ENUb", []):
        (idx,) = struct.unpack(">i", raw[:4])
        f = np.array(struct.unpack("<15f", raw[4:64]), float)
        if idx >= 0:
            children.append(ChildBox(idx, f[0:3], f[3:6], f[9:12], f[12], f[13]))
    if not (len(ids) == len(xyz) == len(vel)):
        raise ValueError(f"tile {lod}/{y}/{x}: inconsistent chunk lengths")
    return Tile(lod, y, x, ids, xyz, vel, children)


def child_address(tile: Tile, child: ChildBox) -> tuple[int, int, int]:
    return tile.lod + 1, 2 * tile.y + child.index // 2, 2 * tile.x + child.index % 2


def box_overlaps(child: ChildBox, aoi_xyz: np.ndarray, margin: float) -> bool:
    """Does the AOI outline (points on the sphere) overlap the child's east/north square?"""
    rel = aoi_xyz - child.centre
    e, n = rel @ child.east, rel @ child.north
    return not (
        e.max() < -child.half_east - margin
        or e.min() > child.half_east + margin
        or n.max() < -child.half_north - margin
        or n.min() > child.half_north + margin
    )


def bbox_outline(bbox: tuple[float, float, float, float], per_side: int = 16) -> np.ndarray:
    """Points along the bbox edges and inside it, on the sphere (for projected overlap tests)."""
    w, s, e, n = bbox
    lons, lats = np.meshgrid(np.linspace(w, e, per_side), np.linspace(s, n, per_side))
    return lonlat_to_ngv(lons.ravel(), lats.ravel())


# --------------------------------------------------------------------------- client


class ExplorerClient:
    """Cached, rate-limited access to the Explorer's tiles and point endpoint."""

    def __init__(
        self,
        cache_dir: str | Path,
        base_url: str = BASE_URL,
        delay_s: float = 0.4,
        session: requests.Session | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.cache_dir = Path(cache_dir)
        self.delay_s = delay_s
        self.session = session or requests.Session()
        self.session.headers.setdefault("User-Agent", USER_AGENT)
        self._last = 0.0
        self.n_requests = 0

    def _wait(self) -> None:
        gap = time.monotonic() - self._last
        if gap < self.delay_s:
            time.sleep(self.delay_s - gap)
        self._last = time.monotonic()

    def _request(self, method: str, url: str, **kw) -> requests.Response:
        for attempt in range(4):
            self._wait()
            self.n_requests += 1
            try:
                resp = self.session.request(method, url, timeout=300, **kw)
            except requests.RequestException:
                if attempt == 3:
                    raise
                time.sleep(5 * (attempt + 1))
                continue
            if resp.status_code in (429, 502, 503, 504) and attempt < 3:
                time.sleep(10 * (attempt + 1))
                continue
            return resp
        raise RuntimeError("unreachable")

    def catalogue(self, refresh: bool = False) -> list[dict]:
        path = self.cache_dir / "egms-datasets.json"
        if refresh or not path.exists():
            resp = self._request("GET", f"{self.base_url}/egms-datasets.json")
            resp.raise_for_status()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(resp.content)
        return json.loads(path.read_text(encoding="utf-8"))

    def tile(self, dataset: str, lod: int, y: int, x: int) -> Tile | None:
        path = self.cache_dir / dataset / "tiles" / f"{lod}_{y}_{x}_0.ng3d"
        if path.exists():
            blob = path.read_bytes()
        else:
            resp = self._request("GET", f"{self.base_url}/object-layer/{dataset}/{lod}/{y}/{x}/0")
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            blob = resp.content
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(blob)
        return decode_tile(blob, lod, y, x)

    def points(self, dataset: str, ids: list[int]) -> dict:
        """Attributes and series for a batch of point ids (cached by batch content)."""
        key = hashlib.sha1(",".join(map(str, sorted(ids))).encode()).hexdigest()[:16]
        path = self.cache_dir / dataset / "points" / f"{key}.json.gz"
        if path.exists():
            return json.loads(gzip.decompress(path.read_bytes()))
        url = f"{self.base_url}/insar-api/{dataset}/separate?{int(time.time() * 1000)}"
        resp = self._request("POST", url, data=json.dumps([str(i) for i in ids]))
        resp.raise_for_status()
        payload = resp.json()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(gzip.compress(json.dumps(payload).encode()))
        return payload


# --------------------------------------------------------------------------- catalogue


def dataset_meta(entry: dict) -> dict:
    """Track metadata from a catalogue entry name like ``D21-066-L2B-2025-release``."""
    name = entry["name"]
    parts = name.split("-")
    meta = {"dataset": name, "group": entry.get("group"), "attribution": entry.get("attribution")}
    if "L2B" in parts and parts[0][:1] in "AD":
        meta.update(
            productLevel="L2B",
            direction="ascending" if parts[0][0] == "A" else "descending",
            relativeOrbit=int(parts[1]),
        )
    return meta


def _haversine_m(lon1, lat1, lon2, lat2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6_371_000 * math.asin(math.sqrt(a))


def datasets_covering(
    catalogue: list[dict], bbox: tuple[float, float, float, float], group_prefix: str
) -> list[dict]:
    """Catalogue entries in ``group_prefix`` whose bounding spheres reach the bbox."""
    w, s, e, n = bbox
    clon, clat = (w + e) / 2, (s + n) / 2
    reach = _haversine_m(w, s, e, n) / 2
    out = []
    for entry in catalogue:
        if not str(entry.get("group", "")).startswith(group_prefix):
            continue
        spheres = [sp for grp in entry.get("bounding_spheres", []) for sp in grp]
        if any(_haversine_m(clon, clat, sp[0], sp[1]) <= sp[3] + reach for sp in spheres):
            out.append(entry)
    return out


# --------------------------------------------------------------------------- walk


def walk_leaves(
    client: ExplorerClient,
    dataset: str,
    bbox: tuple[float, float, float, float],
    margin_units: float = 0.02,
    max_lod: int = 30,
) -> Iterator[Tile]:
    """Depth-first walk from the root, yielding tiles without children that overlap the bbox."""
    aoi = bbox_outline(bbox)
    stack = [(0, 0, 0)]
    while stack:
        lod, y, x = stack.pop()
        tile = client.tile(dataset, lod, y, x)
        if tile is None:
            continue
        nexts = [c for c in tile.children if box_overlaps(c, aoi, margin_units)]
        if not tile.children or lod >= max_lod:
            yield tile
            continue
        stack.extend(child_address(tile, c) for c in nexts)


def index_points(
    client: ExplorerClient, dataset: str, bbox: tuple[float, float, float, float]
) -> pl.DataFrame:
    """Every point of ``dataset`` inside ``bbox``: id, position and mean velocity (from tiles)."""
    w, s, e, n = bbox
    frames = []
    for tile in walk_leaves(client, dataset, bbox):
        lon, lat = tile.lonlat
        inside = (lon >= w) & (lon <= e) & (lat >= s) & (lat <= n)
        if inside.any():
            frames.append(
                pl.DataFrame({
                    "explorer_id": tile.ids[inside],
                    "lon": lon[inside],
                    "lat": lat[inside],
                    "mean_velocity_tile": tile.velocity[inside],
                    "tile": f"{tile.lod}/{tile.y}/{tile.x}",
                })
            )
    if not frames:
        return pl.DataFrame(schema={"explorer_id": pl.UInt64, "lon": pl.Float64, "lat": pl.Float64,
                                    "mean_velocity_tile": pl.Float64, "tile": pl.Utf8,
                                    "dataset": pl.Utf8})
    return (
        pl.concat(frames)
        .unique("explorer_id", keep="first", maintain_order=True)
        .with_columns(pl.lit(dataset).alias("dataset"))
    )


# --------------------------------------------------------------------------- points


def payload_to_wide(payload: dict) -> pl.DataFrame:
    """One ``separate`` response -> wide table shaped like an official EGMS CSV.

    Columns: ``pid`` (the EGMS pid), ``explorer_id``, every attribute the server sends,
    then one ``YYYYMMDD`` column per acquisition (LOS displacement, mm).
    """
    labels = payload.get("labels") or {}
    attr_names = payload["metadata"]["labels"]
    rows = []
    for key, values in payload["metadata"]["metadata"].items():
        rec = {"explorer_id": int(key.split("_")[0])}
        for name, val in zip(attr_names, values, strict=True):
            rec[name] = val
        pid = str(rec.pop("egms_pid", "")).removesuffix("_u64")
        rec["pid"] = pid
        flat = payload["measurements"].get(key, [])
        for i in range(0, len(flat) - 1, 2):
            date = labels.get(str(int(flat[i])))
            if date is not None:
                rec[date] = flat[i + 1]
        rows.append(rec)
    if not rows:
        return pl.DataFrame()
    wide = pl.DataFrame(rows, infer_schema_length=None)
    dates = sorted(c for c in wide.columns if len(c) == 8 and c.isdigit())
    attrs = [c for c in wide.columns if c not in dates and c not in ("pid", "explorer_id")]
    return wide.select(
        pl.col("pid").cast(pl.Utf8),
        pl.col("explorer_id").cast(pl.UInt64),
        *attrs,
        *[pl.col(d).cast(pl.Float64) for d in dates],
    )


def fetch_wide(
    client: ExplorerClient, dataset: str, ids: Iterable[int], batch: int = 200,
    progress: bool = True,
) -> pl.DataFrame:
    ids = [int(i) for i in ids]
    parts = []
    for k in range(0, len(ids), batch):
        part = payload_to_wide(client.points(dataset, ids[k : k + batch]))
        if part.height:
            parts.append(part)
        if progress:
            print(f"  {dataset}: {min(k + batch, len(ids))}/{len(ids)} points", flush=True)
    if not parts:
        return pl.DataFrame()
    wide = pl.concat(parts, how="diagonal_relaxed")
    dates = sorted(c for c in wide.columns if len(c) == 8 and c.isdigit())
    return wide.select([c for c in wide.columns if c not in dates] + dates)
