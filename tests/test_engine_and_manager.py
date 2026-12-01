"""In-process tests for the deterministic engine and prefetch manager."""

import shutil
import threading
import time
from pathlib import Path

import pytest

from app.batching import (
    BadImageError,
    build_batch,
    manifest_hex,
    shuffled_order,
    total_batches,
)
from app.db import Store
from app.prefetch import (
    ManifestMismatchError,
    PrefetchManager,
    make_session_id,
)


@pytest.fixture()
def sample_dir(tmp_path: Path) -> Path:
    src = Path(__file__).resolve().parent.parent / "samples"
    dst = tmp_path / "samples"
    shutil.copytree(src, dst)
    return dst


@pytest.fixture()
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "progress.db"


@pytest.fixture()
def store(db_path: Path) -> Store:
    return Store(db_path)


def test_shuffle_is_seed_deterministic():
    a = shuffled_order(10, 42)
    b = shuffled_order(10, 42)
    c = shuffled_order(10, 7)
    assert a == b
    assert a != c
    assert sorted(a) == list(range(10))


def test_batch_bytes_deterministic_across_builds(sample_dir: Path):
    b1 = build_batch(sample_dir, seed=42, batch_size=3, batch_idx=0)
    b2 = build_batch(sample_dir, seed=42, batch_size=3, batch_idx=0)
    assert [i.filename for i in b1.items] == [i.filename for i in b2.items]
    assert b1.sha256 == b2.sha256
    for x, y in zip(b1.items, b2.items):
        assert x.png_bytes == y.png_bytes
        assert x.left == y.left and x.top == y.top
        assert x.png_bytes[:8] == b"\x89PNG\r\n\x1a\n"


def test_different_seed_changes_order_and_crops(sample_dir: Path):
    b1 = build_batch(sample_dir, seed=1, batch_size=3, batch_idx=0)
    b2 = build_batch(sample_dir, seed=2, batch_size=3, batch_idx=0)
    names1 = [i.filename for i in b1.items]
    names2 = [i.filename for i in b2.items]
    assert names1 != names2 or any(
        x.left != y.left or x.top != y.top for x, y in zip(b1.items, b2.items)
    )


def test_last_batch_is_short(sample_dir: Path):
    # 10 images, batch size 3 -> spans of 3,3,3,1
    assert total_batches(sample_dir, 3) == 4
    last = build_batch(sample_dir, seed=42, batch_size=3, batch_idx=3)
    assert len(last.items) == 1


def test_bad_image_reports_filename_and_no_partial(sample_dir: Path):
    good = sample_dir / "sample_00.png"
    bad = sample_dir / "broken.jpg"
    bad.write_bytes(b"\xff\xd8\xff\xe0not-a-real-jpeg" + b"\x00" * 50)
    # Locate the bad file's batch via the deterministic permutation,
    # without triggering a build (which would raise on the bad file).
    files = sorted(p.name for p in sample_dir.iterdir())
    order = shuffled_order(len(files), 99)
    bad_pos = order.index(files.index("broken.jpg"))
    found_idx = bad_pos // 3
    with pytest.raises(BadImageError) as exc:
        build_batch(sample_dir, seed=99, batch_size=3, batch_idx=found_idx)
    assert exc.value.filenames == ["broken.jpg"]
    assert good.exists()


def test_confirm_semantics_and_restart_resume(
    sample_dir: Path, store: Store, db_path: Path
):
    mgr = PrefetchManager(store, sample_dir)
    meta, created = mgr.get_or_create_session(seed=42, batch_size=3)
    assert created is True
    total = meta.total
    assert total == 4

    # Re-creating with same parameters returns the same session id.
    again, created2 = mgr.get_or_create_session(42, 3)
    assert again.session_id == meta.session_id and created2 is False

    batch0 = mgr.get_next_batch(meta.session_id)
    assert batch0.batch_idx == 0

    # Confirming out of order is rejected and does not move the cursor.
    status, nxt = mgr.confirm(meta.session_id, 1)
    assert status == "gap" and nxt == 0

    # Duplicate of an *unconfirmed* batch is also a gap (nothing to repeat).
    status, nxt = mgr.confirm(meta.session_id, 5)
    assert status == "gap"

    status, nxt = mgr.confirm(meta.session_id, 0)
    assert status == "ok" and nxt == 1

    # Repeated confirmation must never skip a batch.
    status, nxt = mgr.confirm(meta.session_id, 0)
    assert status == "duplicate" and nxt == 1

    # Next delivery is batch 1.
    batch1 = mgr.get_next_batch(meta.session_id)
    assert batch1.batch_idx == 1

    # Simulate restart: new manager, same DB and images.
    mgr.shutdown()
    store.close()
    store2 = Store(db_path)
    mgr2 = PrefetchManager(store2, sample_dir)
    mgr2.restore()
    meta2 = mgr2.get_meta(meta.session_id)
    assert meta2 is not None and meta2.next_batch == 1

    rebuilt = mgr2.get_next_batch(meta.session_id)
    assert rebuilt.batch_idx == 1
    assert rebuilt.sha256 == batch1.sha256
    for x, y in zip(rebuilt.items, batch1.items):
        assert x.png_bytes == y.png_bytes and x.filename == y.filename
    mgr2.shutdown()
    store2.close()
    store.close()


def test_prefetch_two_slots_and_ordering_gate(sample_dir: Path, store: Store):
    # Slow builds: a batch takes 0.15s. Two workers => batch 0 and 1 run
    # concurrently; a third slot must not exist.
    mgr = PrefetchManager(store, sample_dir, build_delay=0.15)
    meta, _ = mgr.get_or_create_session(seed=7, batch_size=2)  # 5 batches
    sid = meta.session_id

    # Wait briefly for the pool to pick up work.
    deadline = time.time() + 2
    while time.time() < deadline:
        info = mgr.debug_slots(sid)
        states = {s["batch_idx"]: s["state"] for s in info["slots"]}
        if states.get(0) in ("ready", "running") and states.get(1) in (
            "ready",
            "running",
        ):
            break
        time.sleep(0.02)
    info = mgr.debug_slots(sid)
    idxs = sorted(s["batch_idx"] for s in info["slots"])
    assert idxs == [0, 1], "only current + one prefetch slot may exist"
    assert info["next_batch"] == 0

    # Even if batch 1 finishes first, GET must deliver batch 0.
    start = time.time()
    delivered = mgr.get_next_batch(sid)
    assert delivered.batch_idx == 0
    # Both ran in parallel on 2 workers, so the first GET returns well under
    # two serial build times.
    assert time.time() - start < 0.25

    mgr.confirm(sid, 0)
    delivered2 = mgr.get_next_batch(sid)
    assert delivered2.batch_idx == 1
    mgr.shutdown()
    store.close()


def test_restore_rejects_changed_manifest(sample_dir: Path, store: Store,
                                          db_path: Path):
    mgr = PrefetchManager(store, sample_dir)
    meta, _ = mgr.get_or_create_session(seed=4, batch_size=2)
    mgr.shutdown()
    store.close()

    # Swap in a different image set: manifest must no longer match.
    (sample_dir / "sample_00.png").unlink()
    store2 = Store(db_path)
    mgr2 = PrefetchManager(store2, sample_dir)
    with pytest.raises(ManifestMismatchError):
        mgr2.restore()
    mgr2.shutdown()
    store2.close()


def test_bad_batch_retries_after_repair(sample_dir: Path, store: Store):
    bad = sample_dir / "broken.jpg"
    bad.write_bytes(b"truncated" * 20)
    mgr = PrefetchManager(store, sample_dir)
    meta, _ = mgr.get_or_create_session(seed=11, batch_size=2)
    sid = meta.session_id

    # Find the batch containing the bad file via the permutation.
    files = sorted(p.name for p in sample_dir.iterdir())
    order = shuffled_order(len(files), 11)
    bad_idx = order.index(files.index("broken.jpg")) // 2

    if bad_idx != 0:
        for idx in range(bad_idx):
            mgr.get_next_batch(sid)
            mgr.confirm(sid, idx)

    with pytest.raises(BadImageError):
        mgr.get_next_batch(sid)
    # Cursor untouched.
    assert mgr.get_meta(sid).next_batch == bad_idx

    # Repair: replace with a valid generated PNG under the same name.
    from PIL import Image

    Image.new("RGB", (256, 256), (10, 20, 30)).save(bad, format="PNG")
    ok = mgr.get_next_batch(sid)  # retry same batch
    assert ok.batch_idx == bad_idx
    assert all(i.filename != "broken.jpg" or i.png_bytes for i in ok.items)
    mgr.shutdown()
    store.close()
