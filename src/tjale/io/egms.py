"""Client for the EGMS archive API.

Follows the official example notebook (github.com/copernicus-land/egms-api):

1. A CLMS API service key (JSON with ``private_key``, ``client_id``, ``user_id``,
   ``token_uri``) signs a short-lived RS256 JWT assertion.
2. The assertion is exchanged at ``token_uri`` for a bearer access token
   (OAuth 2.0 JWT-bearer grant).
3. ``POST /search`` returns matching products (``hits``) and a query ``id``.
4. ``GET /download/{filename}?id={query_id}`` streams one product.

The query id expires when unused, so each download session starts with a fresh search.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import jwt
import requests

DEFAULT_API_BASE = "https://egms.land.copernicus.eu/insar-api/archive"
DEFAULT_TOKEN_FILE = "~/.config/tjale/egms_token.json"
JWT_GRANT = "urn:ietf:params:oauth:grant-type:jwt-bearer"
MAX_BBOX_DEG = 5.0
USER_AGENT = "tjale-research/0.1 (EGMS archive client)"

REQUIRED_KEY_FIELDS = ("private_key", "client_id", "user_id", "token_uri")
LIST_ENDPOINTS = (
    "levels",
    "releases",
    "swaths",
    "relative_orbits",
    "bursts",
    "directions",
    "tile_ids",
    "product_types",
)


class EgmsError(RuntimeError):
    """Raised when the EGMS API returns an error or an unexpected response."""


# --------------------------------------------------------------------------- auth


def token_file_path(explicit: str | os.PathLike[str] | None = None) -> Path:
    """Resolve the service-key path: argument > EGMS_TOKEN_FILE > default location."""
    raw = explicit or os.environ.get("EGMS_TOKEN_FILE") or DEFAULT_TOKEN_FILE
    return Path(raw).expanduser()


def load_service_key(path: str | os.PathLike[str] | None = None) -> dict[str, str]:
    p = token_file_path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"No CLMS API service key at {p}. Generate one on land.copernicus.eu, save it "
            "outside the repository, and/or set EGMS_TOKEN_FILE."
        )
    with open(p, encoding="utf-8") as fh:
        key = json.load(fh)
    missing = [f for f in REQUIRED_KEY_FIELDS if not key.get(f)]
    if missing:
        raise EgmsError(f"Service key {p} is missing fields: {missing}")
    return key


def build_assertion(key: dict[str, str], now: float | None = None, lifetime_s: int = 3600) -> str:
    """Signed RS256 JWT used to request an access token."""
    issued = int(now if now is not None else time.time())
    claims = {
        "iss": key["client_id"],
        "sub": key["user_id"],
        "aud": key["token_uri"],
        "iat": issued,
        "exp": issued + lifetime_s,
    }
    return jwt.encode(claims, key["private_key"].encode("utf-8"), algorithm="RS256")


def request_access_token(key: dict[str, str], session: requests.Session) -> str:
    resp = session.post(
        key["token_uri"],
        headers={
            "Accept": "application/json",
            "Content-Type": "application/x-www-form-urlencoded",
        },
        data={"grant_type": JWT_GRANT, "assertion": build_assertion(key)},
        timeout=60,
    )
    if resp.status_code != 200:
        raise EgmsError(f"Token exchange failed: HTTP {resp.status_code}: {resp.text[:300]}")
    token = resp.json().get("access_token")
    if not token:
        raise EgmsError("Token exchange response has no access_token.")
    return token


# --------------------------------------------------------------------------- search


def bbox_to_corners(bbox: tuple[float, float, float, float]) -> list[list[float]]:
    """(min_lon, min_lat, max_lon, max_lat) -> four [lon, lat] corners, as the API expects."""
    min_lon, min_lat, max_lon, max_lat = bbox
    if min_lon >= max_lon or min_lat >= max_lat:
        raise ValueError(f"Invalid bbox {bbox}")
    if max_lon - min_lon > MAX_BBOX_DEG or max_lat - min_lat > MAX_BBOX_DEG:
        raise ValueError(f"bbox {bbox} exceeds the API limit of {MAX_BBOX_DEG} degrees")
    return [[min_lon, max_lat], [min_lon, min_lat], [max_lon, min_lat], [max_lon, max_lat]]


@dataclass
class SearchResult:
    query_id: str
    hits: list[dict[str, Any]]
    query: dict[str, Any] = field(default_factory=dict)

    @property
    def total_bytes(self) -> int:
        return int(sum(int(h.get("filesize") or 0) for h in self.hits))


class EgmsClient:
    def __init__(
        self,
        token_file: str | os.PathLike[str] | None = None,
        api_base: str = DEFAULT_API_BASE,
        session: requests.Session | None = None,
    ) -> None:
        self.api_base = api_base.rstrip("/")
        self.session = session or requests.Session()
        self.session.headers.setdefault("User-Agent", USER_AGENT)
        self._token_file = token_file
        self._access_token: str | None = None

    # -- auth helpers
    def _token(self, refresh: bool = False) -> str:
        if self._access_token is None or refresh:
            key = load_service_key(self._token_file)
            self._access_token = request_access_token(key, self.session)
        return self._access_token

    def _headers(self, refresh: bool = False) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._token(refresh)}", "Accept": "application/json"}

    def _request(self, method: str, url: str, **kwargs: Any) -> requests.Response:
        """One retry with a fresh access token on 401 (token lifetime is undocumented)."""
        resp = self.session.request(method, url, headers=self._headers(), **kwargs)
        if resp.status_code == 401:
            resp = self.session.request(method, url, headers=self._headers(refresh=True), **kwargs)
        return resp

    # -- metadata
    def list(self, what: str) -> Any:
        if what not in LIST_ENDPOINTS:
            raise ValueError(f"Unknown list endpoint {what!r}. Choose from {LIST_ENDPOINTS}")
        resp = self._request("GET", f"{self.api_base}/{what}", timeout=60)
        if resp.status_code != 200:
            raise EgmsError(f"GET /{what} failed: HTTP {resp.status_code}: {resp.text[:300]}")
        return resp.json()

    # -- search
    def search(
        self,
        levels: list[str],
        releases: list[str],
        bbox: tuple[float, float, float, float] | None = None,
        **filters: Any,
    ) -> SearchResult:
        """Search products. Extra filters use the API names, e.g. ``direction="ascending"``,
        ``relativeOrbit=146``, ``swath="IW2"``, ``burstCycle="0840"``, ``tileId="E40N30"``."""
        query: dict[str, Any] = {"id": None, "levels": levels, "releases": releases}
        if bbox is not None:
            query["bbox"] = bbox_to_corners(bbox)
        query.update({k: v for k, v in filters.items() if v is not None})
        # The official notebook sends the body as a JSON string without a Content-Type header.
        resp = self._request("POST", f"{self.api_base}/search", data=json.dumps(query), timeout=120)
        if resp.status_code != 200:
            raise EgmsError(f"POST /search failed: HTTP {resp.status_code}: {resp.text[:300]}")
        body = resp.json()
        if not body.get("status", False):
            raise EgmsError(f"Search rejected: {body.get('message', body)}")
        hits = list(body.get("hits") or [])
        return SearchResult(query_id=str(body["id"]), hits=hits, query=query)

    # -- download
    def download_url(self, filename: str, query_id: str) -> str:
        return f"{self.api_base}/download/{filename}?id={query_id}"

    def download(
        self,
        hit: dict[str, Any],
        query_id: str,
        dest_dir: str | os.PathLike[str],
        overwrite: bool = False,
        chunk_bytes: int = 1 << 20,
    ) -> Path:
        """Stream one product to ``dest_dir``. Writes to ``.part`` and renames on success,
        so an interrupted download never looks complete."""
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        target = dest_dir / hit["filename"]
        expected = int(hit.get("filesize") or 0)
        complete = target.exists() and (not expected or target.stat().st_size == expected)
        if complete and not overwrite:
            return target
        part = target.with_name(target.name + ".part")
        url = self.download_url(hit["filename"], query_id)
        with self._request("GET", url, stream=True, timeout=600) as resp:
            if resp.status_code != 200:
                raise EgmsError(
                    f"Download of {hit['filename']} failed: HTTP {resp.status_code}: "
                    f"{resp.text[:300]}"
                )
            with open(part, "wb") as fh:
                for chunk in resp.iter_content(chunk_size=chunk_bytes):
                    fh.write(chunk)
        size = part.stat().st_size
        if expected and size != expected:
            part.unlink(missing_ok=True)
            raise EgmsError(f"{hit['filename']}: got {size} bytes, expected {expected}")
        part.replace(target)
        return target


# --------------------------------------------------------------------------- manifest


def sha256_of(path: Path, chunk_bytes: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(path: Path, result: SearchResult, extra: dict[str, Any] | None = None) -> None:
    """Record what a search returned (never the query id: it is a short-lived credential)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "query": {k: v for k, v in result.query.items() if k != "id"},
        "n_products": len(result.hits),
        "total_bytes": result.total_bytes,
        "hits": result.hits,
        **(extra or {}),
    }
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def read_manifest(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def human_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"
