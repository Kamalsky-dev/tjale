"""Smoke test of a running API: ``python scripts/smoke_api.py http://127.0.0.1:8000``.

Standard library only, so it can run outside the container it tests. Sends a synthetic
segment (5 points, seasonal motion plus noise) to ``/score`` twice: as it is, and with a
40 mm/yr change from mid-2024. The first must stay silent and the second must alarm.
"""

import json
import math
import random
import sys
import time
import urllib.error
import urllib.request
from datetime import date, timedelta


def payload(change_mm_yr: float = 0.0, model: str = "west_sweden", seed: int = 0) -> dict:
    rng = random.Random(seed)
    dates = [date(2020, 1, 5) + timedelta(days=12 * i) for i in range(180)]
    start = date(2024, 6, 1)

    def value(d: date) -> float:
        season = 2.0 * math.cos(2 * math.pi * d.timetuple().tm_yday / 365.25)
        ramp = change_mm_yr * max((d - start).days, 0) / 365.25
        return round(season - ramp + rng.gauss(0, 1.5), 2)

    return {"model": model, "dates": [d.isoformat() for d in dates],
            "disp_mm": [[value(d) for d in dates] for _ in range(5)]}


def call(url: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def main(base: str) -> None:
    for attempt in range(60):
        try:
            health = call(f"{base}/health")
            break
        except (urllib.error.URLError, OSError):
            if attempt == 59:
                raise
            time.sleep(1)
    print("health:", health)
    for model in ("west_sweden", "north_malmbanan"):
        if model not in health["models"]:
            sys.exit(f"{model} is not served")
        for change, expected in ((0.0, False), (40.0, True)):
            r = call(f"{base}/score", payload(change, model))
            print(f"{model}, change {change:g} mm/yr: alarm={r['alarm']} "
                  f"first={r['first_alarm']} max p={r['max_probability']:.4f}")
            if r["alarm"] is not expected:
                sys.exit(f"expected alarm={expected}")
    print("ok")


if __name__ == "__main__":
    main(sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "http://127.0.0.1:8000")
