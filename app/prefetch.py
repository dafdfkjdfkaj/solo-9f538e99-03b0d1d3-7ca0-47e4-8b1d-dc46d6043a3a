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

Fetch/confirm overlap
---------------------
The cursor is mirrored from SQLite into memory for every confirmation
result, including ``duplicate``/``gap`` (whose reply already reports the
committed cursor), and it is updated under the session lock *before* the
confirm response is produced. A fetch captures ``(next_batch, future)``
under that lock, waits on the future **without** holding the lock (so a
confirm for the same session is never blocked by a slow crop), and re-checks
the cursor after the build completes:

* cursor unchanged -> return the batch together with the captured
  ``next_batch`` (images, ``batch_idx`` and ``next_batch`` all from the
  same generation);
* cursor advanced -> the answer would mix the old batch with new progress,
  so the fetch loops and serves the new first-unconfirmed batch (or 409 if
  that confirmation finished the stream).

A confirm that lands while a fetch is in flight is therefore linearized
either before it (old batch, old cursor) or before the fetch's answer
(new batch, new cursor); never a mix.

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


@dataclass(frozen=True)
class Delivery:
    """One successful fetch: batch payload plus its generation's cursor.

    ``batch_idx``, ``next_batch`` and the items all belong to the same
    snapshot; a concurrent confirmation can never advance ``next_batch``
    past the batch that is actually being returned.
    """

    result: BatchResult
    next_batch: int
    total: int

    @property
    def batch_idx(self) -> int:
        return self.result.batch_idx

    @property
    def items(self):
        return self.result.items

    @property
    def sha256(self) -> str:
        return self.result.sha256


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
                return self._snapshot(state), False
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
            return self._snapshot(state), created

    def get_meta(self, session_id: str) -> SessionMeta | None:
        state = self._sessions.get(session_id)
        if state is None:
            return None
        with state.lock:
            return self._snapshot(state)

    def list_sessions(self) -> list[SessionMeta]:
        with self._table_lock:
            states = list(self._sessions.values())
        return [self._snapshot(state) for state in states]

    @staticmethod
    def _snapshot(state: _SessionState) -> SessionMeta:
        """Copy of the meta fields that mutate at runtime (call under lock).

        ``next_batch`` is only written while holding ``state.lock``, so a
        snapshot pairs the cursor with the rest of the session parameters
        without a torn read.
        """
        meta = state.meta
        return SessionMeta(
            session_id=meta.session_id,
            seed=meta.seed,
            batch_size=meta.batch_size,
            manifest=meta.manifest,
            total=meta.total,
            next_batch=meta.next_batch,
        )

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
            self._ensure_prefetch_locked(state)

    def _ensure_prefetch_locked(self, state: _SessionState) -> None:
        """Body of :meth:`_ensure_prefetch`; caller must hold ``state.lock``."""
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

    def get_next_batch(self, session_id: str) -> Delivery:
        """Block until the current (next unconfirmed) batch is ready.

        Returns a :class:`Delivery` whose ``batch_idx``, ``next_batch`` and
        items come from one cursor snapshot.

        A confirmation may land while this fetch is waiting. That is safe:
        the cursor and the future are captured together under the session
        lock; if the build finishes *after* a confirmation advanced the
        cursor, delivering the old batch would pair old images with the new
        ``next_batch``, so the fetch starts over on the new first-unconfirmed
        batch. If the confirmation finished the whole stream, StopIteration
        is raised (HTTP 409). A fetch that captured its cursor before the
        confirm still returns the full old batch with the old ``next_batch``
        — that is the allowed "answered as of before the confirm" case.

        Raises KeyError for an unknown session and BadImageError when the
        batch contains undecodable images; the cursor is not advanced and
        the same batch is resubmitted for retry.
        """
        state = self._sessions.get(session_id)
        if state is None:
            raise KeyError(session_id)
        while True:
            with state.lock:
                meta = state.meta
                if meta.next_batch >= meta.total:
                    raise StopIteration(session_id)
                wanted = meta.next_batch
                total = meta.total
                # A slot may be missing after a restart/cleanup; resubmit
                # under the same lock rather than race another fetch.
                self._ensure_prefetch_locked(state)
                future = state.slots[wanted]
            # Block outside the session lock so a confirm for this session
            # is never held up by a slow crop/build.
            result = future.result()  # re-raises BadImageError etc.
            with state.lock:
                if state.meta.next_batch == wanted:
                    # Generation is unchanged: same batch, same cursor.
                    return Delivery(result=result, next_batch=wanted, total=total)
                # A confirmation advanced the cursor while we waited (and
                # possibly removed our slot). Fall through and serve the new
                # current batch, or raise StopIteration if fully confirmed.
            self._ensure_prefetch(state)  # resubmit failed/missing slots

    def confirm(self, session_id: str, batch_idx: int) -> tuple[str, int]:
        """Confirm a batch; report the committed cursor.

        The result comes straight from the SQLite transaction, and the
        in-memory cursor is mirrored for every status — not only ``ok``. A
        retry that arrives after a first confirm committed therefore
        answers ``duplicate`` with the *advanced* cursor, and the mirrored
        cursor is already advanced when that response is produced. A new
        fetch issued after it observes ``next_batch`` accordingly.

        The mirror is updated before any prefetch work happens, so the
        reported cursor and the delivery gate never disagree.
        """
        state = self._sessions.get(session_id)
        if state is None:
            return "unknown", -1
        status, new_next = self._store.confirm_batch(session_id, batch_idx)
        with state.lock:
            if status != "unknown" and new_next >= 0:
                # Mirror the committed cursor. Confirmations may land in a
                # different order than their DB commits (the store lock is
                # released before the mirror is taken), so only ever move
                # the cursor forward.
                if new_next > state.meta.next_batch:
                    state.meta.next_batch = new_next
                self._ensure_prefetch_locked(state)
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
