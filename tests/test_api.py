"""HTTP-level tests against the FastAPI app via Starlette TestClient."""

import base64
import shutil
from pathlib import Path

import pytest
from starlette.testclient import TestClient


@pytest.fixture()
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    samples = tmp_path / "samples"
    shutil.copytree(Path(__file__).resolve().parent.parent / "samples", samples)
    db = tmp_path / "progress.db"
    monkeypatch.setenv("IMAGE_DIR", str(samples))
    monkeypatch.setenv("DB_PATH", str(db))
    return samples, db


@pytest.fixture()
def client(env):
    # Import after env vars are set; each test gets a fresh app instance.
    import importlib

    import app.main as main

    importlib.reload(main)
    with TestClient(main.app) as c:
        yield c


def _create(client: TestClient, seed: int = 42, batch_size: int = 3) -> dict:
    r = client.post("/sessions", json={"seed": seed, "batch_size": batch_size})
    assert r.status_code == 201, r.text
    return r.json()


def test_docs_and_health(client: TestClient):
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/docs").status_code == 200
    assert client.get("/openapi.json").status_code == 200


def test_full_flow_determinism_and_confirm_rules(client: TestClient):
    sess = _create(client)
    sid = sess["session_id"]
    assert sess["total_batches"] == 4

    r1 = client.get(f"/sessions/{sid}/batches/next")
    assert r1.status_code == 200
    b1 = r1.json()
    assert b1["batch_idx"] == 0 and len(b1["items"]) == 3
    # PNG magic bytes survive base64 transport.
    raw = base64.b64decode(b1["items"][0]["png_base64"])
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"

    # Re-fetch without confirming returns the same batch with the same bytes.
    r1b = client.get(f"/sessions/{sid}/batches/next").json()
    assert r1b["batch_idx"] == 0
    assert r1b["batch_sha256"] == b1["batch_sha256"]

    # Gap confirmations are refused.
    r = client.post(f"/sessions/{sid}/confirm", json={"batch_idx": 2})
    assert r.status_code == 409 and r.json()["status"] == "gap"

    # Confirm batch 0, then a duplicate confirmation must not skip.
    r = client.post(f"/sessions/{sid}/confirm", json={"batch_idx": 0})
    assert r.status_code == 200 and r.json()["next_batch"] == 1
    r = client.post(f"/sessions/{sid}/confirm", json={"batch_idx": 0})
    assert r.status_code == 409
    body = r.json()
    assert body["status"] == "duplicate" and body["next_batch"] == 1

    # Next delivery is batch 1.
    b2 = client.get(f"/sessions/{sid}/batches/next").json()
    assert b2["batch_idx"] == 1

    # Unknown session -> 404.
    assert client.get("/sessions/nope/batches/next").status_code == 404
    assert client.post("/sessions/nope/confirm", json={"batch_idx": 0}).status_code == 404


def test_restart_resumes_with_identical_bytes(env, client: TestClient):
    samples, db = env
    sess = _create(client, seed=123, batch_size=4)
    sid = sess["session_id"]
    before = client.get(f"/sessions/{sid}/batches/next").json()
    client.post(f"/sessions/{sid}/confirm", json={"batch_idx": 0})
    pending = client.get(f"/sessions/{sid}/batches/next").json()
    assert pending["batch_idx"] == 1
    captured_sha = pending["batch_sha256"]
    captured_items = [(i["filename"], i["sha256"], i["crop_left"], i["crop_top"])
                      for i in pending["items"]]

    # Restart: drop the client (lifespan shutdown) and build a fresh app
    # against the same SQLite file and sample directory.
    client.__exit__(None, None, None)
    import importlib

    import app.main as main

    importlib.reload(main)
    with TestClient(main.app) as client2:
        # Same seed/batch size must resolve to the same session id.
        sess2 = client2.post(
            "/sessions", json={"seed": 123, "batch_size": 4}
        ).json()
        assert sess2["session_id"] == sid
        assert sess2["next_batch"] == 1
        again = client2.get(f"/sessions/{sid}/batches/next").json()
        assert again["batch_idx"] == 1
        assert again["batch_sha256"] == captured_sha
        rebuilt_items = [
            (i["filename"], i["sha256"], i["crop_left"], i["crop_top"])
            for i in again["items"]
        ]
        assert rebuilt_items == captured_items


def test_bad_image_422_reports_filename_and_retries(env, client: TestClient):
    samples, _ = env
    (samples / "broken.jpg").write_bytes(b"\xff\xd8\xff\xe0garbage" * 10)

    sess = _create(client, seed=5, batch_size=2)
    sid = sess["session_id"]
    # Advance until the batch containing broken.jpg is the current one.
    while True:
        r = client.get(f"/sessions/{sid}/batches/next")
        if r.status_code == 422:
            err = r.json()
            assert err["bad_images"] == ["broken.jpg"]
            break
        idx = r.json()["batch_idx"]
        client.post(f"/sessions/{sid}/confirm", json={"batch_idx": idx})

    detail = client.get(f"/sessions/{sid}").json()
    cursor_before = detail["next_batch"]

    # Retrying still fails while the file is broken; cursor never moves.
    assert client.get(f"/sessions/{sid}/batches/next").status_code == 422
    detail = client.get(f"/sessions/{sid}").json()
    assert detail["next_batch"] == cursor_before

    # Repair the file; retry now succeeds on the same batch.
    from PIL import Image

    Image.new("RGB", (256, 256), (1, 2, 3)).save(samples / "broken.jpg", format="PNG")
    r = client.get(f"/sessions/{sid}/batches/next")
    assert r.status_code == 200
    assert r.json()["batch_idx"] == cursor_before


def test_all_batches_confirmed_returns_409(client: TestClient):
    sess = _create(client, seed=1, batch_size=3)
    sid = sess["session_id"]
    total = sess["total_batches"]
    for idx in range(total):
        r = client.get(f"/sessions/{sid}/batches/next")
        assert r.status_code == 200 and r.json()["batch_idx"] == idx
        assert client.post(
            f"/sessions/{sid}/confirm", json={"batch_idx": idx}
        ).status_code == 200
    assert client.get(f"/sessions/{sid}/batches/next").status_code == 409
