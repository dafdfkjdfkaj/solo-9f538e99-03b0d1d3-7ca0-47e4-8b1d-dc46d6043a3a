#!/usr/bin/env python3
"""End-to-end smoke test against a real uvicorn process.

Scenarios exercised (the acceptance points from the spec):

  1. Session creation and deterministic batch fetch (shuffle + random crop).
  2. Prefetch ordering: with slow builds, batch 1 can finish first, but the
     next-batch endpoint must still deliver batch 0 until it is confirmed.
  3. Repeated / gap confirmations never skip a batch.
  4. Restart before confirming the current batch: resume at the same batch
     index with byte-identical images and crop boxes.
  5. Corrupt image: HTTP 422 with the offending filename, no cursor advance,
     and the same batch succeeds after the file is repaired.
  6. Fetch/confirm overlap: a GET immediately after a 409 duplicate serves
     the cursor that reply reported; a GET overlapping its confirm returns
     either the complete batch with a matching cursor or 409, never 500;
     after the last confirmation a new GET is always 409.
  7. /docs is served.

The script provisions its own temp directories and starts/stops uvicorn
itself, so it can also run against the container image by pointing
BASE_URL at the container and skipping the --spawn behavior (see README).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import os
import shutil
import signal
import socket
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.parse import quote

import httpx

ROOT = Path(__file__).resolve().parent.parent


def wait_port(port: int, timeout: float = 20.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.1)
    raise TimeoutError(f"server on port {port} did not come up")


def spawn_server(venv_python: str, image_dir: Path, db_path: Path,
                 port: int, build_delay: float) -> subprocess.Popen:
    env = os.environ.copy()
    env["IMAGE_DIR"] = str(image_dir)
    env["DB_PATH"] = str(db_path)
    env["BUILD_DELAY"] = str(build_delay)
    cmd = [
        venv_python, "-m", "uvicorn", "app.main:app",
        "--host", "127.0.0.1", "--port", str(port),
    ]
    proc = subprocess.Popen(
        cmd, cwd=str(ROOT), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    wait_port(port)
    return proc


def stop(proc: subprocess.Popen) -> str:
    proc.send_signal(signal.SIGINT)
    try:
        out, _ = proc.communicate(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, _ = proc.communicate()
    return out


def check(cond: bool, msg: str) -> None:
    print(("  PASS " if cond else "  FAIL ") + msg)
    if not cond:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--python", default=str(ROOT / ".venv" / "bin" / "python"))
    parser.add_argument("--port", type=int, default=8077)
    args = parser.parse_args()

    work = Path(tempfile.mkdtemp(prefix="batch-smoke-"))
    image_dir = work / "samples"
    db_path = work / "progress.db"
    shutil.copytree(ROOT / "samples", image_dir)
    print(f"workdir: {work}")

    # ---------------------------------------------------------------- server 1
    print("[1] start server with BUILD_DELAY=0.3 (slow augmentation)")
    proc = spawn_server(args.python, image_dir, db_path, args.port, build_delay=0.3)
    base = f"http://127.0.0.1:{args.port}"
    try:
        check(httpx.get(f"{base}/docs").status_code == 200, "/docs is served")
        check(httpx.get(f"{base}/health").status_code == 200, "/health ok")

        print("[2] create session seed=42 batch_size=3 (10 imgs -> 4 batches)")
        r = httpx.post(f"{base}/sessions", json={"seed": 42, "batch_size": 3})
        check(r.status_code == 201, f"session created: {r.status_code}")
        sess = r.json()
        sid = sess["session_id"]
        check(sess["total_batches"] == 4, "total_batches == 4")

        # Idempotent creation.
        r2 = httpx.post(f"{base}/sessions", json={"seed": 42, "batch_size": 3}).json()
        check(r2["session_id"] == sid and r2["created"] is False,
              "same seed/size resolves to same session (idempotent)")

        print("[3] prefetch ordering: two workers, later batch may finish first")
        # Give the two workers time to be deep into batch 0 and batch 1.
        time.sleep(0.4)
        debug = httpx.get(f"{base}/sessions/{sid}/debug").json()
        idxs = sorted(s["batch_idx"] for s in debug["slots"])
        check(idxs == [0, 1], f"exactly current+one prefetch slot: {idxs}")

        t0 = time.time()
        b0 = httpx.get(f"{base}/sessions/{sid}/batches/next").json()
        dt = time.time() - t0
        check(b0["batch_idx"] == 0, "first delivery is batch 0 even if 1 finished first")
        check(dt < 0.55, f"GET returned quickly thanks to prefetch ({dt:.2f}s)")

        # Without confirming, re-fetch keeps returning batch 0.
        b0_again = httpx.get(f"{base}/sessions/{sid}/batches/next").json()
        check(b0_again["batch_sha256"] == b0["batch_sha256"],
              "re-fetch before confirm returns identical bytes")

        print("[4] confirmation rules: gap refused, duplicate does not skip")
        gap = httpx.post(f"{base}/sessions/{sid}/confirm", json={"batch_idx": 2})
        check(gap.status_code == 409 and gap.json()["status"] == "gap",
              "confirming a future batch is rejected (no skip)")
        ok = httpx.post(f"{base}/sessions/{sid}/confirm", json={"batch_idx": 0})
        check(ok.status_code == 200 and ok.json()["next_batch"] == 1,
              "confirm batch 0 -> cursor 1")
        dup = httpx.post(f"{base}/sessions/{sid}/confirm", json={"batch_idx": 0})
        check(dup.status_code == 409 and dup.json()["status"] == "duplicate"
              and dup.json()["next_batch"] == 1,
              "duplicate confirmation leaves cursor at 1")

        print("[5] fetch batch 1 but DO NOT confirm, then restart")
        b1 = httpx.get(f"{base}/sessions/{sid}/batches/next").json()
        check(b1["batch_idx"] == 1, "current unconfirmed batch is 1")
        items_sig = [(i["filename"], i["sha256"], i["crop_left"], i["crop_top"])
                     for i in b1["items"]]
        raw_sig = [
            hashlib.sha256(base64.b64decode(i["png_base64"])).hexdigest()
            for i in b1["items"]
        ]
    finally:
        log1 = stop(proc)

    # ---------------------------------------------------------------- server 2
    print("[6] restart server against the same SQLite file and images")
    proc = spawn_server(args.python, image_dir, db_path, args.port, build_delay=0.0)
    try:
        r = httpx.post(f"{base}/sessions", json={"seed": 42, "batch_size": 3}).json()
        check(r["session_id"] == sid and r["next_batch"] == 1,
              "restart resumes at first unconfirmed batch (1)")
        b1b = httpx.get(f"{base}/sessions/{sid}/batches/next").json()
        check(b1b["batch_idx"] == 1, "restarted service still delivers batch 1")
        check(b1b["batch_sha256"] == b1["batch_sha256"],
              "batch-level sha256 identical after restart")
        items_sig2 = [(i["filename"], i["sha256"], i["crop_left"], i["crop_top"])
                      for i in b1b["items"]]
        check(items_sig2 == items_sig,
              "filenames, crop boxes and per-image hashes identical after restart")
        raw_sig2 = [
            hashlib.sha256(base64.b64decode(i["png_base64"])).hexdigest()
            for i in b1b["items"]
        ]
        check(raw_sig2 == raw_sig, "decoded image bytes identical after restart")

        print("[7] corrupt image: 422 names the file, no advance, retry works")
        # Finish the original session first; its manifest predates the
        # corruption, so the bad-image scenario gets its own session whose
        # manifest includes the corrupt file.
        cursor = httpx.get(f"{base}/sessions/{sid}").json()["next_batch"]
        for idx in range(cursor, 4):
            rr = httpx.get(f"{base}/sessions/{sid}/batches/next")
            check(rr.status_code == 200 and rr.json()["batch_idx"] == idx,
                  f"draining original session batch {idx}")
            cr = httpx.post(f"{base}/sessions/{sid}/confirm", json={"batch_idx": idx})
            check(cr.status_code == 200, f"confirm batch {idx}")
        check(httpx.get(f"{base}/sessions/{sid}/batches/next").status_code == 409,
              "original session fully confirmed (409 end-of-stream)")

        bad = image_dir / "broken.jpg"
        bad.write_bytes(b"\xff\xd8\xff\xe0" + b"not-an-image" * 30)
        bad_sess = httpx.post(
            f"{base}/sessions", json={"seed": 5, "batch_size": 2}
        ).json()
        bsid = bad_sess["session_id"]
        check(bsid != sid, "corrupt-file run gets its own session")
        bad_cursor = 0
        while True:
            rr = httpx.get(f"{base}/sessions/{bsid}/batches/next")
            if rr.status_code == 422:
                break
            idx = rr.json()["batch_idx"]
            cr = httpx.post(f"{base}/sessions/{bsid}/confirm",
                            json={"batch_idx": idx})
            check(cr.status_code == 200, f"confirm batch {idx} while hunting bad file")
            bad_cursor = idx + 1
        err = rr.json()
        check(err["bad_images"] == ["broken.jpg"],
              f"422 reports the bad filename: {err.get('bad_images')}")
        check(httpx.get(f"{base}/sessions/{bsid}").json()["next_batch"] == bad_cursor,
              "cursor held at the failing batch")
        rr2 = httpx.get(f"{base}/sessions/{bsid}/batches/next")
        check(rr2.status_code == 422, "retry still 422 while file stays broken")
        check(httpx.get(f"{base}/sessions/{bsid}").json()["next_batch"] == bad_cursor,
              "cursor did not advance on bad batch")

        from PIL import Image

        Image.new("RGB", (256, 256), (9, 9, 9)).save(bad, format="PNG")
        rr3 = httpx.get(f"{base}/sessions/{bsid}/batches/next")
        check(rr3.status_code == 200 and rr3.json()["batch_idx"] == bad_cursor,
              "same batch succeeds after repair (retry, no skip)")

        print("[8] drain remaining batches of the bad-file session; end -> 409")
        idx = bad_cursor + 1
        total_b = bad_sess["total_batches"]
        httpx.post(f"{base}/sessions/{bsid}/confirm",
                   json={"batch_idx": bad_cursor})
        while idx < total_b:
            rr = httpx.get(f"{base}/sessions/{bsid}/batches/next")
            check(rr.status_code == 200 and rr.json()["batch_idx"] == idx,
                  f"draining batch {idx} in order")
            httpx.post(f"{base}/sessions/{bsid}/confirm", json={"batch_idx": idx})
            idx += 1
        check(httpx.get(f"{base}/sessions/{bsid}/batches/next").status_code == 409,
              f"all {total_b} batches confirmed -> 409")

        print("[9] fetch/confirm overlap: duplicate reply drives the next GET")
        ov = httpx.post(
            f"{base}/sessions", json={"seed": 21, "batch_size": 2}
        ).json()
        osid = ov["session_id"]
        ob0 = httpx.get(f"{base}/sessions/{osid}/batches/next").json()
        check(ob0["batch_idx"] == 0 and ob0["next_batch"] == 0
              and len(ob0["items"]) == 2,
              "overlap session: batch 0 with next_batch 0")
        cr = httpx.post(f"{base}/sessions/{osid}/confirm", json={"batch_idx": 0})
        check(cr.status_code == 200 and cr.json()["next_batch"] == 1,
              "confirm batch 0 -> cursor 1")
        dr = httpx.post(f"{base}/sessions/{osid}/confirm", json={"batch_idx": 0})
        check(dr.status_code == 409 and dr.json()["status"] == "duplicate",
              "repeat confirm -> 409 duplicate")
        reported = dr.json()["next_batch"]
        ob1 = httpx.get(f"{base}/sessions/{osid}/batches/next").json()
        check(ob1["batch_idx"] == reported and ob1["next_batch"] == reported,
              f"GET right after duplicate serves reported cursor {reported} "
              f"(got batch_idx={ob1['batch_idx']})")
        check(len(ob1["items"]) == 2, "batch payload and cursor are one generation")

        print("[10] last-batch GET overlapping its confirm; then 409")
        last_idx = ov["total_batches"] - 1
        for idx in range(1, last_idx):
            rr = httpx.get(f"{base}/sessions/{osid}/batches/next").json()
            check(rr["batch_idx"] == idx, f"ordered fetch batch {idx}")
            httpx.post(f"{base}/sessions/{osid}/confirm", json={"batch_idx": idx})

        # Fire the GET of the last batch concurrently with its confirm; the
        # service must answer with the complete last batch or 409, never 500.
        statuses = []
        bodies = []

        def _get_last():
            r = httpx.get(f"{base}/sessions/{osid}/batches/next", timeout=10)
            statuses.append(r.status_code)
            bodies.append(r.json() if r.headers.get("content-type", "").startswith(
                "application/json") else {})

        def _confirm_last():
            httpx.post(f"{base}/sessions/{osid}/confirm",
                       json={"batch_idx": last_idx}, timeout=10)

        import threading

        gt = threading.Thread(target=_get_last)
        ct = threading.Thread(target=_confirm_last)
        gt.start(); ct.start(); gt.join(); ct.join()
        check(statuses and statuses[0] in (200, 409),
              f"overlapped last GET status is 200 or 409 (got {statuses})")
        if statuses[0] == 200:
            body = bodies[0]
            # broken.jpg was added in step 7, so recount the sample set.
            n_images = sum(
                1 for p in image_dir.iterdir()
                if p.is_file() and p.suffix.lower() in
                {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp", ".tif", ".tiff"}
            )
            expected_items = min(2, n_images - last_idx * 2)
            check(body["batch_idx"] == last_idx, "200 body is the last batch")
            check(len(body["items"]) == expected_items,
                  f"200 body is the complete last batch ({len(body['items'])} items)")
            check(body["next_batch"] == last_idx,
                  "200 body pairs the last batch with the pre-confirm cursor")
        check(httpx.get(f"{base}/sessions/{osid}/batches/next", timeout=10).status_code
              == 409,
              "new GET after the final confirm is 409")

        print("[11] /docs is served")
        check(httpx.get(f"{base}/docs").status_code == 200, "/docs is served")
    finally:
        log2 = stop(proc)

    print(f"\nALL SMOKE CHECKS PASSED (artifacts left in {work})")
    (work / "server1.log").write_text(log1)
    (work / "server2.log").write_text(log2)


if __name__ == "__main__":
    main()
