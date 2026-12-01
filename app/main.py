"""FastAPI application: training batch loading service.

Endpoints (interactive docs at GET /docs):

  POST /sessions                 submit seed + batch size, get a session
  GET  /sessions                 list sessions and their progress
  GET  /sessions/{id}            session detail
  GET  /sessions/{id}/batches/next
                                 fetch the next unconfirmed batch (blocks
                                 until prepared; later batches wait behind
                                 it; safe to overlap with confirm — a reply
                                 never mixes an old batch with a newer
                                 cursor)
  POST /sessions/{id}/confirm    confirm a batch after the checkpoint is
                                 written (duplicates never skip a batch;
                                 the reply's next_batch is authoritative
                                 for fetches issued after it)
  GET  /sessions/{id}/debug      inspect worker/prefetch state
  GET  /health                   liveness probe
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .batching import BadImageError
from .db import Store
from .prefetch import ManifestMismatchError, PrefetchManager

IMAGE_DIR = Path(os.environ.get("IMAGE_DIR", "/data/samples"))
DB_PATH = Path(os.environ.get("DB_PATH", "/data/progress.db"))
# Test-only hook: seconds of artificial work per batch build.
BUILD_DELAY = float(os.environ.get("BUILD_DELAY", "0"))


class SessionCreate(BaseModel):
    seed: int = Field(..., description="Random seed; fixes shuffle order and crop boxes")
    batch_size: int = Field(..., gt=0, description="Number of images per batch")


class BatchItemOut(BaseModel):
    filename: str
    width: int
    height: int
    crop_left: int
    crop_top: int
    crop_size: int
    sha256: str
    content_type: str
    # Base64 keeps the JSON contract self-contained; training side decodes it.
    png_base64: str


class BatchOut(BaseModel):
    session_id: str
    batch_idx: int
    next_batch: int
    total_batches: int
    items: list[BatchItemOut]
    batch_sha256: str


class ConfirmIn(BaseModel):
    batch_idx: int = Field(..., ge=0)


class ConfirmOut(BaseModel):
    session_id: str
    batch_idx: int
    status: str  # ok | duplicate | gap
    next_batch: int
    total_batches: int
    detail: str


manager: PrefetchManager | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global manager
    store = Store(DB_PATH)
    manager = PrefetchManager(store, IMAGE_DIR, build_delay=BUILD_DELAY)
    try:
        manager.restore()
    except ManifestMismatchError as exc:
        # Refuse to start: rebuilding against a changed image set would
        # silently break the byte-identical resume guarantee.
        store.close()
        raise RuntimeError(
            f"{exc} — restore the original sample set or start with a fresh "
            f"DB_PATH (database: {DB_PATH})"
        ) from exc
    yield
    manager.shutdown()
    store.close()


app = FastAPI(
    title="Training Batch Loading Service",
    version="1.0.0",
    description=(
        "Deterministic, checkpoint-aware batch delivery. Submit a seed and "
        "batch size, fetch shuffled/random-cropped batches, and confirm each "
        "batch after writing the checkpoint. Progress survives restarts. "
        "Fetches may overlap confirms: a batch reply's batch_idx, images and "
        "next_batch always come from one cursor snapshot."
    ),
    lifespan=lifespan,
)


def _mgr() -> PrefetchManager:
    assert manager is not None
    return manager


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "image_dir": str(IMAGE_DIR), "db": str(DB_PATH)}


@app.post("/sessions", status_code=201)
def create_session(body: SessionCreate) -> dict:
    if not IMAGE_DIR.is_dir():
        raise HTTPException(500, f"image directory not found: {IMAGE_DIR}")
    meta, created = _mgr().get_or_create_session(body.seed, body.batch_size)
    return {
        "session_id": meta.session_id,
        "seed": meta.seed,
        "batch_size": meta.batch_size,
        "next_batch": meta.next_batch,
        "total_batches": meta.total,
        "manifest": meta.manifest,
        "created": created,
    }


@app.get("/sessions")
def list_sessions() -> dict:
    metas = _mgr().list_sessions()
    return {
        "sessions": [
            {
                "session_id": m.session_id,
                "seed": m.seed,
                "batch_size": m.batch_size,
                "next_batch": m.next_batch,
                "total_batches": m.total,
                "manifest": m.manifest,
            }
            for m in metas
        ]
    }


@app.get("/sessions/{session_id}")
def session_detail(session_id: str) -> dict:
    meta = _mgr().get_meta(session_id)
    if meta is None:
        raise HTTPException(404, f"unknown session: {session_id}")
    return {
        "session_id": meta.session_id,
        "seed": meta.seed,
        "batch_size": meta.batch_size,
        "next_batch": meta.next_batch,
        "total_batches": meta.total,
        "manifest": meta.manifest,
    }


@app.get("/sessions/{session_id}/batches/next")
def next_batch(session_id: str) -> BatchOut:
    mgr = _mgr()
    if mgr.get_meta(session_id) is None:
        raise HTTPException(404, f"unknown session: {session_id}")
    meta = mgr.get_meta(session_id)
    if meta is None:
        raise HTTPException(404, f"unknown session: {session_id}")
    try:
        delivery = mgr.get_next_batch(session_id)
    except StopIteration:
        raise HTTPException(409, "all batches confirmed")
    except BadImageError as exc:
        # Cursor is untouched; the same batch is retried on the next call.
        return JSONResponse(
            status_code=422,
            content={
                "detail": "one or more images could not be decoded; fix the "
                "files and retry this batch (no progress was consumed)",
                "bad_images": exc.filenames,
                "session_id": session_id,
            },
        )
    import base64

    # batch_idx, next_batch, total and items are one snapshot captured by
    # the manager: a concurrent confirmation can never make next_batch
    # disagree with the images being returned.
    result = delivery.result
    items = [
        BatchItemOut(
            filename=item.filename,
            width=item.width,
            height=item.height,
            crop_left=item.left,
            crop_top=item.top,
            crop_size=224,
            sha256=item.sha256,
            content_type="image/png",
            png_base64=base64.b64encode(item.png_bytes).decode("ascii"),
        )
        for item in result.items
    ]
    return BatchOut(
        session_id=session_id,
        batch_idx=result.batch_idx,
        next_batch=delivery.next_batch,
        total_batches=delivery.total,
        items=items,
        batch_sha256=result.sha256,
    )


@app.post("/sessions/{session_id}/confirm")
def confirm_batch(session_id: str, body: ConfirmIn) -> ConfirmOut:
    status, new_next = _mgr().confirm(session_id, body.batch_idx)
    meta = _mgr().get_meta(session_id)
    if status == "unknown":
        raise HTTPException(404, f"unknown session: {session_id}")
    details = {
        "ok": "batch confirmed and cursor advanced",
        "duplicate": "batch was already confirmed; cursor unchanged (no skip)",
        "gap": (
            f"batch {body.batch_idx} is not the next unconfirmed batch; "
            "confirmations may not skip batches"
        ),
    }
    http_status = 200 if status == "ok" else 409
    return JSONResponse(
        status_code=http_status,
        content=ConfirmOut(
            session_id=session_id,
            batch_idx=body.batch_idx,
            status=status,
            next_batch=new_next,
            total_batches=meta.total,
            detail=details[status],
        ).model_dump(),
    )


@app.get("/sessions/{session_id}/debug")
def debug_session(session_id: str) -> dict:
    info = _mgr().debug_slots(session_id)
    if info is None:
        raise HTTPException(404, f"unknown session: {session_id}")
    return {"session_id": session_id, "max_workers": 2, **info}
