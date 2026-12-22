import runpy
from datetime import date
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from tjale import config  # noqa: E402
from tjale import detect as dt  # noqa: E402
from tjale.api import create_app  # noqa: E402
from tjale.baselines import ProductMatrix, residuals  # noqa: E402
from tjale.dl import d5, serve  # noqa: E402

payload = runpy.run_path(str(Path(__file__).parents[1] / "scripts" / "smoke_api.py"))["payload"]


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "data_dir", lambda: tmp_path)  # a server without EGMS data
    return TestClient(create_app())


def test_server_without_data_still_scores(client):
    h = client.get("/health").json()
    assert h["segments"] == 0 and h["models"] == ["north_malmbanan", "west_sweden"]
    assert client.get("/segments").status_code == 503


@pytest.mark.parametrize("model", ["west_sweden", "north_malmbanan"])
def test_change_alarms_and_quiet_series_does_not(client, model):
    quiet = client.post("/score", json=payload(0.0, model)).json()
    moving = client.post("/score", json=payload(40.0, model)).json()
    assert not quiet["alarm"] and quiet["first_alarm"] is None
    assert moving["alarm"] and "2024-06-01" < moving["first_alarm"] < "2025-06-01"
    assert "did not survive" in moving["caveat"]


def test_scores_equal_the_benchmark_pipeline(client):
    body = payload(10.0)
    body["disp_mm"][0][170] = None
    for row in body["disp_mm"]:
        row[165] = None  # nobody reports: the date must be dropped from the output
    r = client.post("/score", json=body).json()
    dates = [date.fromisoformat(d) for d in body["dates"]]
    Y = np.array(body["disp_mm"], dtype=float)
    st = dt.SegTrack("explorer_A1-x", ["s"], np.zeros(1), np.zeros(1), dates,
                     dt.draw_t0(dates, 1, np.random.default_rng(0)))
    pm = ProductMatrix("x", np.arange(5), dates, Y)
    st.R["B1"] = dt.median_series(residuals(pm, None, "B1", dt.SPLIT),
                                  {"s": np.arange(5)}, ["s"])
    s = d5.series_set([st])
    model = serve.scorer("west_sweden").model
    want = d5.a4_scores(model, s, np.arange(1), "cpu")["clean_max"][0]
    assert r["max_probability"] == pytest.approx(want, abs=1e-6)
    assert body["dates"][165] not in r["dates"] and body["dates"][170] in r["dates"]


def test_bad_requests_are_refused(client):
    def status(**change):
        return client.post("/score", json=payload() | change).status_code

    good = payload()
    assert status(model="../secrets") == 404
    assert status(disp_mm=good["disp_mm"][:2]) == 422  # too few points
    assert status(disp_mm=[r[:-1] for r in good["disp_mm"]]) == 422  # wrong length
    assert status(dates=good["dates"][::-1]) == 422  # not increasing
    assert status(dates=[], disp_mm=[]) == 422
    assert status(disp_mm=[[0.0] * 180] * 5) == 422  # no variation
    late = {"dates": good["dates"][115:], "disp_mm": [r[115:] for r in good["disp_mm"]]}
    assert status(**late) == 422  # too short a baseline


def test_tampered_weights_are_refused(tmp_path):
    for f in serve.WEIGHTS.glob("d5_west_sweden.*"):
        (tmp_path / f.name).write_bytes(f.read_bytes())
    with open(tmp_path / "d5_west_sweden.pt", "ab") as fh:
        fh.write(b"x")
    with pytest.raises(ValueError, match="do not match"):
        serve.Scorer("west_sweden", tmp_path)
