"""FastAPI application for CiteLens."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from .context_meter import compute_context_telemetry
from .llm import CHAT_SYSTEM_PROMPT, generate_studio, stream_chat_answer, validate_base_url
from .mcp_server import build_mcp_config
from .pdf_parser import MAX_PDF_BYTES, PDFValidationError, parse_pdf_bytes
from .research import clamp_subqueries, execute_research_pipeline
from .store import CiteLensStore
from .verifier import verify_answer

logger = logging.getLogger(__name__)


class ChatHistoryItem(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatStreamRequest(BaseModel):
    doc_id: str
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)
    history: list[ChatHistoryItem] = Field(default_factory=list)
    api_key: str | None = None
    base_url: str | None = None
    model: str | None = None


class StudioGenerateRequest(BaseModel):
    doc_id: str
    mode: Literal["summary", "flashcards", "outline"] = "summary"


class ResearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    doc_id: str | None = None
    scope: Literal["current", "all"] = "current"
    max_subqueries: int = 3
    top_k_per_hop: int = Field(default=4, ge=1, le=12)
    llm_base_url: str | None = None
    llm_api_key: str | None = None
    llm_model: str | None = None


def _sse_event(event: str, payload: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def create_app(
    data_dir: Path | None = None,
    embedder: Any | None = None,
) -> FastAPI:
    """Create and configure the CiteLens FastAPI application."""
    store = CiteLensStore(data_dir=data_dir, embedder=embedder)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await run_in_threadpool(store.seed_sample_if_empty)
        yield

    application = FastAPI(
        title="CiteLens API",
        version="0.2.0",
        description="Local NotebookLM & Verifiable PDF Research Workspace",
        lifespan=lifespan,
    )
    application.state.store = store

    # CORS configuration
    allowed_origins = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]
    extra_origin = os.environ.get("CITELENS_ALLOWED_ORIGIN", "").strip()
    if extra_origin:
        for origin in extra_origin.split(","):
            origin = origin.strip()
            if origin and origin not in allowed_origins:
                allowed_origins.append(origin)

    application.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.get("/api/health")
    async def health() -> dict[str, Any]:
        doc_count = await run_in_threadpool(store.count_documents)
        return {
            "status": "ok",
            "embedder": store.embedder.backend_name,
            "documents": doc_count,
        }

    @application.get("/api/documents")
    async def list_documents() -> dict[str, Any]:
        docs = await run_in_threadpool(store.list_documents)
        return {"documents": docs}

    @application.post("/api/documents/upload", status_code=201)
    async def upload_document(file: UploadFile = File(...)) -> dict[str, Any]:
        filename = file.filename or "uploaded.pdf"
        # Read up to MAX_PDF_BYTES + 1 to reject oversized payloads cleanly without OOM
        data = await file.read(MAX_PDF_BYTES + 1)
        if len(data) > MAX_PDF_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds maximum allowed size of {MAX_PDF_BYTES // (1024 * 1024)} MB.",
            )
        try:
            parsed = await run_in_threadpool(parse_pdf_bytes, data, filename)
        except PDFValidationError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

        doc = await run_in_threadpool(
            store.add_document,
            data,
            filename,
            parsed,
            is_sample=False,
        )
        return {"document": doc}

    @application.get("/api/documents/{doc_id}/pdf")
    async def get_document_pdf(doc_id: str) -> FileResponse:
        doc = await run_in_threadpool(store.get_document, doc_id)
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found.")
        pdf_path = Path(doc["pdf_path"]).resolve()
        pdf_root = store.pdf_dir.resolve()
        if not pdf_path.is_relative_to(pdf_root):
            raise HTTPException(status_code=403, detail="Invalid PDF path.")
        if not pdf_path.is_file():
            raise HTTPException(status_code=404, detail="PDF file missing on disk.")
        return FileResponse(
            path=str(pdf_path),
            media_type="application/pdf",
            filename=doc["filename"],
        )

    @application.get("/api/documents/{doc_id}/chunks")
    async def get_document_chunks(doc_id: str) -> dict[str, Any]:
        doc = await run_in_threadpool(store.get_document, doc_id)
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found.")
        chunks = await run_in_threadpool(store.get_chunks, doc_id)
        return {
            "doc_id": doc_id,
            "chunks": chunks,
        }

    @application.delete("/api/documents/{doc_id}")
    async def delete_document(doc_id: str) -> dict[str, Any]:
        deleted = await run_in_threadpool(store.delete_document, doc_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Document not found.")
        return {"deleted": True, "id": doc_id}

    @application.post("/api/chat/stream")
    async def chat_stream(req: ChatStreamRequest) -> StreamingResponse:
        doc = await run_in_threadpool(store.get_document, req.doc_id)
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found.")
        query = req.query.strip()
        if not query:
            raise HTTPException(status_code=400, detail="Query cannot be empty.")

        if req.base_url:
            try:
                await run_in_threadpool(validate_base_url, req.base_url)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        retrieved = await run_in_threadpool(store.search_hybrid, req.doc_id, query, req.top_k)
        history_dicts = [h.model_dump() for h in req.history]
        telemetry = compute_context_telemetry(
            CHAT_SYSTEM_PROMPT,
            retrieved,
            history_dicts,
            query,
        )

        try:
            mode, token_stream = await stream_chat_answer(
                query,
                retrieved,
                history=history_dicts,
                api_key=req.api_key,
                base_url=req.base_url,
                model=req.model,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        async def event_generator() -> AsyncIterator[str]:
            yield _sse_event("retrieval", {"doc_id": req.doc_id, "chunks": retrieved})
            yield _sse_event("context_telemetry", telemetry)

            tokens: list[str] = []
            try:
                async for tok in token_stream:
                    tokens.append(tok)
                    yield _sse_event("token", {"token": tok})
            except Exception:
                logger.exception("LLM stream failed for doc_id=%s", req.doc_id)
                yield _sse_event(
                    "error",
                    {"message": "LLM stream failed; please check model settings."},
                )
                return

            full_answer = "".join(tokens)
            verification = verify_answer(full_answer, retrieved)
            yield _sse_event("verification", verification)
            yield _sse_event(
                "done",
                {
                    "mode": mode,
                    "answer": full_answer,
                    "verification": verification,
                },
            )

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @application.post("/api/research/stream")
    async def research_stream(req: ResearchRequest) -> StreamingResponse:
        query = req.query.strip()
        if not query:
            raise HTTPException(status_code=400, detail="Query cannot be empty.")

        if req.scope == "current":
            if not req.doc_id:
                raise HTTPException(status_code=400, detail="doc_id is required when scope='current'.")
            doc = await run_in_threadpool(store.get_document, req.doc_id)
            if not doc:
                raise HTTPException(status_code=404, detail="Document not found.")
        else:
            doc_count = await run_in_threadpool(store.count_documents)
            if doc_count == 0:
                raise HTTPException(status_code=404, detail="No indexed documents available.")

        if req.llm_base_url:
            try:
                await run_in_threadpool(validate_base_url, req.llm_base_url)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        clamped_subqueries = clamp_subqueries(req.max_subqueries)

        async def event_generator() -> AsyncIterator[str]:
            try:
                async for evt_name, payload in execute_research_pipeline(
                    store,
                    query=query,
                    doc_id=req.doc_id,
                    scope=req.scope,
                    max_subqueries=clamped_subqueries,
                    top_k_per_hop=req.top_k_per_hop,
                    llm_base_url=req.llm_base_url,
                    llm_api_key=req.llm_api_key,
                    llm_model=req.llm_model,
                ):
                    yield _sse_event(evt_name, payload)
            except Exception:
                logger.exception("Research stream failed for scope=%s doc_id=%s", req.scope, req.doc_id)
                yield _sse_event(
                    "error",
                    {"message": "Research pipeline failed; please verify inputs and model settings."},
                )

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @application.get("/api/mcp/config")
    async def mcp_config() -> dict[str, Any]:
        return build_mcp_config(data_dir=store.data_dir)

    @application.post("/api/studio/generate")
    async def studio_generate(req: StudioGenerateRequest) -> dict[str, Any]:
        doc = await run_in_threadpool(store.get_document, req.doc_id)
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found.")
        chunks = await run_in_threadpool(store.get_chunks, req.doc_id)
        try:
            result = await run_in_threadpool(generate_studio, chunks, req.mode, doc["title"])
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"doc_id": req.doc_id, **result}

    # Auto-mount built frontend dist if present (must be registered after /api/* routes)
    env_dist = os.environ.get("CITELENS_FRONTEND_DIST", "").strip()
    dist_candidates = [
        Path(env_dist) if env_dist else None,
        Path(__file__).resolve().parents[3] / "frontend" / "dist",
        Path.cwd() / "frontend" / "dist",
    ]
    for frontend_dist in dist_candidates:
        if frontend_dist is not None and frontend_dist.is_dir():
            application.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")
            break

    return application


app = create_app()
