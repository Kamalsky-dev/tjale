"""Configuration loading: regions, EGMS releases (vintages) and pipeline settings."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date, datetime
from functools import cache
from pathlib import Path
from typing import Any

import yaml


def repo_root() -> Path:
    """Directory that holds pyproject.toml (the repository root)."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").exists():
            return parent
    raise FileNotFoundError("Could not locate the repository root (pyproject.toml).")


def config_dir() -> Path:
    return repo_root() / "config"


def data_dir() -> Path:
    """Root of all data. Override with the TJALE_DATA_DIR environment variable."""
    env = os.environ.get("TJALE_DATA_DIR")
    return Path(env).expanduser() if env else repo_root() / "data"


@cache
def _load_yaml(name: str) -> dict[str, Any]:
    with open(config_dir() / name, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def pipeline() -> dict[str, Any]:
    return _load_yaml("pipeline.yaml")


@dataclass(frozen=True)
class Region:
    name: str
    bbox: tuple[float, float, float, float]  # min_lon, min_lat, max_lon, max_lat
    description: str = ""
    phase: int = 1


def regions() -> dict[str, Region]:
    raw = _load_yaml("regions.yaml")["regions"]
    return {
        name: Region(
            name=name,
            bbox=tuple(float(v) for v in spec["bbox"]),  # type: ignore[arg-type]
            description=" ".join(str(spec.get("description", "")).split()),
            phase=int(spec.get("phase", 1)),
        )
        for name, spec in raw.items()
    }


def region(name: str) -> Region:
    all_regions = regions()
    if name not in all_regions:
        raise KeyError(f"Unknown region {name!r}. Known: {sorted(all_regions)}")
    return all_regions[name]


def metric_crs() -> str:
    return _load_yaml("regions.yaml")["metric_crs"]


def events() -> dict[str, dict[str, Any]]:
    return _load_yaml("regions.yaml").get("events", {})


@dataclass(frozen=True)
class Release:
    api_name: str
    label: str
    period_start: date
    period_end: date
    published: date | None
    approx: bool
    status: str


def _as_date(value: Any) -> date | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value))


def releases() -> list[Release]:
    out = []
    for spec in _load_yaml("releases.yaml")["releases"]:
        start, end = spec["period"]
        out.append(
            Release(
                api_name=str(spec["api_name"]),
                label=str(spec["label"]),
                period_start=_as_date(start),  # type: ignore[arg-type]
                period_end=_as_date(end),  # type: ignore[arg-type]
                published=_as_date(spec.get("published")),
                approx=bool(spec.get("approx", False)),
                status=str(spec["status"]),
            )
        )
    return out


def releases_public_before(when: date | datetime) -> list[Release]:
    """Releases an analyst could have used on `when` (published strictly before that day).

    Releases with an unknown publication date are excluded. Releases whose date is only
    approximate are included but keep `approx=True`, so callers can flag the claim.
    """
    day = when.date() if isinstance(when, datetime) else when
    return [r for r in releases() if r.published is not None and r.published < day]
