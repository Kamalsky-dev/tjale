import json

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from tjale.io import egms


@pytest.fixture
def service_key(tmp_path):
    private = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = private.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode()
    key = {
        "private_key": pem,
        "client_id": "client-123",
        "user_id": "user-456",
        "token_uri": "https://auth.example/token",
    }
    path = tmp_path / "egms_token.json"
    path.write_text(json.dumps(key))
    return path, key, private.public_key()


def test_assertion_claims(service_key):
    _, key, public = service_key
    token = egms.build_assertion(key, now=1_700_000_000)
    claims = jwt.decode(
        token, public, algorithms=["RS256"], audience=key["token_uri"],
        options={"verify_exp": False},
    )
    assert claims["iss"] == "client-123"
    assert claims["sub"] == "user-456"
    assert claims["exp"] - claims["iat"] == 3600


def test_missing_key_file_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="EGMS_TOKEN_FILE"):
        egms.load_service_key(tmp_path / "nope.json")


def test_bbox_corners_and_limit():
    corners = egms.bbox_to_corners((11.7, 57.95, 12.35, 58.3))
    assert corners[0] == [11.7, 58.3] and corners[2] == [12.35, 57.95]
    with pytest.raises(ValueError):
        egms.bbox_to_corners((0, 0, 6, 1))


class FakeResponse:
    def __init__(self, status=200, payload=None, content=b""):
        self.status_code = status
        self._payload = payload
        self._content = content
        self.text = json.dumps(payload) if payload is not None else ""

    def json(self):
        return self._payload

    def iter_content(self, chunk_size=1):
        for i in range(0, len(self._content), chunk_size):
            yield self._content[i : i + chunk_size]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeSession:
    """Answers the token exchange, /search and /download like the real API."""

    def __init__(self, content=b"x" * 1000):
        self.headers = {}
        self.calls = []
        self.content = content

    def post(self, url, **kw):
        self.calls.append(("POST", url, kw))
        return FakeResponse(payload={"access_token": "abc"})

    def request(self, method, url, **kw):
        self.calls.append((method, url, kw))
        if url.endswith("/search"):
            return FakeResponse(payload={
                "status": True, "id": "q-1",
                "hits": [{"filename": "EGMS_TEST.zip", "filesize": len(self.content),
                          "direction": "ascending", "relativeOrbit": 146}],
            })
        if "/download/" in url:
            return FakeResponse(content=self.content)
        return FakeResponse(status=404, payload={"message": "nope"})


def test_search_and_download(service_key, tmp_path):
    path, _, _ = service_key
    session = FakeSession()
    client = egms.EgmsClient(token_file=path, session=session)
    result = client.search(levels=["L2B"], releases=["2019-2023"], bbox=(11.7, 57.95, 12.35, 58.3))
    assert result.query_id == "q-1" and result.total_bytes == 1000

    method, url, kw = session.calls[-1]
    body = json.loads(kw["data"])
    assert body["levels"] == ["L2B"] and body["releases"] == ["2019-2023"]
    assert kw["headers"]["Authorization"] == "Bearer abc"

    out = client.download(result.hits[0], result.query_id, tmp_path / "dl")
    assert out.read_bytes() == session.content
    assert not list((tmp_path / "dl").glob("*.part"))


def test_download_size_mismatch_leaves_no_file(service_key, tmp_path):
    path, _, _ = service_key
    client = egms.EgmsClient(token_file=path, session=FakeSession(content=b"short"))
    hit = {"filename": "EGMS_TEST.zip", "filesize": 999}
    with pytest.raises(egms.EgmsError, match="expected 999"):
        client.download(hit, "q-1", tmp_path / "dl")
    assert not list((tmp_path / "dl").iterdir())


def test_manifest_never_stores_query_id(tmp_path):
    result = egms.SearchResult(query_id="secret", hits=[{"filesize": 5}], query={"id": "secret"})
    egms.write_manifest(tmp_path / "m.json", result)
    assert "secret" not in (tmp_path / "m.json").read_text()
