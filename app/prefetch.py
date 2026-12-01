"""Prefetch manager.

Concurrency model
-----------------
One process-wide pool of exactly two worker threads. Per session the manager
keeps at most two prepared batches: the current (next unconfirmed) batch and
the immediately following one. Both are submitted as soon as the session is
created or a confirmation lands, so the two workers can be busy with the
current and next batch simultaneously.

Delivery ordering
------------------
A batch is only ever returned for the session's ``next_batch`` cursor. If the
following batch finishes first it simply waits in its slot: a GET keeps
returning/blocking on the current batch until the training side confirms it
and the cursor advances.

Restart
-------
Prepared bytes live only in memory. On startup every persisted session is
restored from SQLite and its two upcoming batches are resubmitted; because the
engine is deterministic, the rebuilt bytes match the pre-restart bytes exactly.
"""

from __future__ import annotations

import hashlib
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field

from .batching import BatchResult, build_batch, manifest_hex, total_batches
from .db import Store

MAX_WORKERS = 2
PREFETCH_AHEAD = 1  # current batch + one batch ahead


def make_session_id(seed: int, batch_size: int, manifest: str) -> str:
    raw = f"{seed}|{batch_size}|{manifest}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


class ManifestMismatchError(RuntimeError):
    """Persisted session's image set no longer matches the directory."""

    def __init__(self, session_id: str, stored: str, current: str):
        super().__init__(
            f"manifest mismatch for session {session_id}: "
            f"stored={stored[:12]} current={current[:12]}"
        )
        self.session_id = session_id
        self.stored = stored
        self.current = current


@dataclass
class SessionMeta:
    session_id: str
    seed: int
    batch_size: int
    manifest: str
    total: int
    next_batch: int


@dataclass
class _SessionState:
    meta: SessionMeta
    lock: threading.Lock = field(default_factory=threading.Lock)
    # batch index -> in-flight or completed build future
    slots: dict[int, Future] = field(default_factory=dict)


class PrefetchManager:
    def __init__(self, store: Store, image_dir, build_delay: float = 0.0):
        self._store = store
        self._image_dir = image_dir
        self._build_delay = build_delay
        self._pool = ThreadPoolExecutor(
            max_workers=MAX_WORKERS, thread_name_prefix="batch-worker"
        )
        self._sessions: dict[str, _SessionState] = {}
        self._table_lock = threading.Lock()

    # ------------------------------------------------------------------ setup

    def restore(self) -> None:
        """Recreate in-memory state for every persisted session.

        Fails loudly if the on-disk sample set has changed since a session
        was created: silently rebuilding against different files would break
        the byte-identical resume guarantee.
        """
        current_manifest = manifest_hex(self._image_dir)
        for row in self._store.list_sessions():
            if row["manifest"] != current_manifest:
                raise ManifestMismatchError(
                    row["session_id"], row["manifest"], current_manifest
                )
            meta = SessionMeta(
                session_id=row["session_id"],
                seed=row["seed"],
                batch_size=row["batch_size"],
                manifest=row["manifest"],
                total=row["total_batches"],
                next_batch=row["next_batch"],
            )
            state = _SessionState(meta=meta)
            self._sessions[meta.session_id] = state
            self._ensure_prefetch(state)

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)

    # ------------------------------------------------------------- sessions API

    def get_or_create_session(self, seed: int, batch_size: int) -> tuple[SessionMeta, bool]:
        manifest = manifest_hex(self._image_dir)
        session_id = make_session_id(seed, batch_size, manifest)
        with self._table_lock:
            state = self._sessions.get(session_id)
            if state is not None:
                return state.meta, False
            total = total_batches(self._image_dir, batch_size)
            created = self._store.create_session(
                session_id, seed, batch_size, manifest, total
            )
            row = self._store.get_session(session_id)
            meta = SessionMeta(
                session_id=session_id,
                seed=row["seed"],
                batch_size=row["batch_size"],
                manifest=row["manifest"],
                total=row["total_batches"],
                next_batch=row["next_batch"],
            )
            state = _SessionState(meta=meta)
            self._sessions[session_id] = state
            self._ensure_prefetch(state)
            return meta, created

    def get_meta(self, session_id: str) -> SessionMeta | None:
        state = self._sessions.get(session_id)
        return state.meta if state else None

    def list_sessions(self) -> list[SessionMeta]:
        with self._table_lock:
            return [s.meta for s in self._sessions.values()]

    # ------------------------------------------------------------- batch logic

    def _submit(self, state: _SessionState, idx: int) -> Future:
        meta = state.meta
        future = self._pool.submit(
            build_batch,
            self._image_dir,
            seed=meta.seed,
            batch_size=meta.batch_size,
            batch_idx=idx,
            build_delay=self._build_delay,
        )
        state.slots[idx] = future
        return future

    def _ensure_prefetch(self, state: _SessionState) -> None:
        """Guarantee valid futures for next_batch..next_batch+PREFETCH_AHEAD."""
        with state.lock:
            meta = state.meta
            want = range(meta.next_batch, min(meta.total, meta.next_batch + 1 + PREFETCH_AHEAD))
            for idx in want:
                future = state.slots.get(idx)
                # A failed build (e.g. corrupt file) is retried: drop the
                # dead future and resubmit the same deterministic batch.
                if future is not None and future.done() and future.exception() is not None:
                    del state.slots[idx]
                    future = None
                if future is None:
                    self._submit(state, idx)
            # Slots behind the cursor are no longer deliverable.
            for stale in [i for i in state.slots if i < meta.next_batch]:
                state.slots.pop(stale, None)

    def get_next_batch(self, session_id: str) -> BatchResult:
        """Block until the current (next unconfirmed) batch is ready.

        Raises KeyError for an unknown session and BadImageError when the
        batch contains undecodable images; the cursor is not advanced and
        the same batch is resubmitted for retry.
        """
        state = self._sessions.get(session_id)
        if state is None:
            raise KeyError(session_id)
        meta = state.meta
        with state.lock:
            if meta.next_batch >= meta.total:
                raise StopIteration(session_id)
        self._ensure_prefetch(state)
        with state.lock:
            future = state.slots[meta.next_batch]
        # Block outside the session lock so confirms can proceed.
        result = future.result()  # re-raises BadImageError etc.
        self._ensure_prefetch(state)  # resubmit any failed prefetch slot
        return result

    def confirm(self, session_id: str, batch_idx: int) -> tuple[str, int]:
        state = self._sessions.get(session_id)
        if state is None:
            return "unknown", -1
        status, new_next = self._store.confirm_batch(session_id, batch_idx)
        if status == "ok":
            with state.lock:
                state.meta.next_batch = new_next
            self._ensure_prefetch(state)
        return status, new_next

    def debug_slots(self, session_id: str) -> dict | None:
        """Inspect prefetch state (used by the test suite and /debug)."""
        state = self._sessions.get(session_id)
        if state is None:
            return None
        with state.lock:
            slots = []
            for idx, future in sorted(state.slots.items()):
                if future.cancelled():
                    phase = "cancelled"
                elif future.running():
                    phase = "running"
                elif future.done():
                    phase = "error" if future.exception() is not None else "ready"
                else:
                    phase = "queued"
                slots.append({"batch_idx": idx, "state": phase})
            return {
                "next_batch": state.meta.next_batch,
                "total_batches": state.meta.total,
                "slots": slots,
            }
