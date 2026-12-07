"""Comprehensive backend test suite for CiteLens."""

from __future__ import annotations

import asyncio
import io
import json
import socket
from pathlib import Path
from typing import Any

import fitz
import httpx
import pytest
from fastapi.testclient import TestClient

from citelens.context_meter import compute_context_telemetry
from citelens.llm import stream_chat_answer, validate_base_url
from citelens.main import create_app
from citelens.mcp_server import CiteLensMCPServer
from citelens.pdf_parser import parse_pdf_bytes
from citelens.research import decompose_query_deterministic, execute_research_pipeline, plan_subqueries
from citelens.sample_pdf import SAMPLE_FILENAME
from citelens.store import CiteLensStore, HashedNgramEmbedder
from citelens.verifier import verify_answer


def _make_test_pdf_bytes() -> bytes:
    """Create a real 2-page PDF in memory for upload & spatial bbox tests."""
    doc = fitz.open()
    doc.set_metadata({"title": "Quantum Caching in Edge Inference"})

    p1 = doc.new_page(width=612, height=792)
    p1.insert_textbox(
        fitz.Rect(54, 60, 558, 130),
        "1. Overview of Edge Caching\n"
        "Edge inference caches intermediate activations in SRAM to reduce memory bandwidth pressure. "
        "Our experiments show that adaptive eviction decreases tail latency by 42% on mobile NPUs.",
        fontsize=11,
    )
    p1.insert_textbox(
        fitz.Rect(54, 200, 558, 300),
        "2. Thermal Constraints\n"
        "Sustained matrix multiplication increases SoC temperature above 75C unless clock throttling "
        "is engaged during long-context decoding.",
        fontsize=11,
    )

    p2 = doc.new_page(width=612, height=792)
    p2.insert_textbox(
        fitz.Rect(54, 60, 558, 160),
        "3. Experimental Results\n"
        "Adaptive SRAM caching improves energy efficiency by 1.9x and maintains 99.2% token accuracy "
        "relative to uncached FP16 execution.",
        fontsize=11,
    )

    raw = doc.tobytes(deflate=True)
    doc.close()
    return raw


def _parse_sse(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    cur_event: str | None = None
    cur_data: list[str] = []
    for line in raw_text.splitlines():
        if line.startswith("event:"):
            cur_event = line[len("event:") :].strip()
        elif line.startswith("data:"):
            cur_data.append(line[len("data:") :].strip())
        elif line == "" and cur_event is not None:
            payload = json.loads("\n".join(cur_data)) if cur_data else {}
            events.append((cur_event, payload))
            cur_event = None
            cur_data = []
    if cur_event is not None:
        payload = json.loads("\n".join(cur_data)) if cur_data else {}
        events.append((cur_event, payload))
    return events


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    app = create_app(data_dir=tmp_path / "data")
    with TestClient(app) as tc:
        yield tc


def test_health_and_sample_auto_seeding(client: TestClient) -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["documents"] == 1
    assert body["embedder"] in {"bge-small-en-v1.5", "hashed-ngram"}

    docs_resp = client.get("/api/documents")
    assert docs_resp.status_code == 200
    docs = docs_resp.json()["documents"]
    assert len(docs) == 1
    sample = docs[0]
    assert sample["is_sample"] is True
    assert sample["filename"] == SAMPLE_FILENAME
    assert sample["page_count"] == 4
    assert sample["chunk_count"] >= 8

    # Serve raw PDF bytes
    pdf_resp = client.get(f"/api/documents/{sample['id']}/pdf")
    assert pdf_resp.status_code == 200
    assert pdf_resp.headers["content-type"] == "application/pdf"
    assert pdf_resp.content.startswith(b"%PDF-")

    # Verify chunks have valid 1-indexed pages and normalized bounding boxes
    chunks_resp = client.get(f"/api/documents/{sample['id']}/chunks")
    assert chunks_resp.status_code == 200
    chunks = chunks_resp.json()["chunks"]
    assert len(chunks) == sample["chunk_count"]
    pages_seen = set()
    for ch in chunks:
        assert 1 <= ch["page"] <= 4
        pages_seen.add(ch["page"])
        x0, y0, x1, y1 = ch["bbox"]
        assert 0.0 <= x0 < x1 <= 1.0
        assert 0.0 <= y0 < y1 <= 1.0
        assert len(ch["text"]) > 0
    assert pages_seen == {1, 2, 3, 4}


def test_pdf_upload_bbox_extraction_and_deletion(client: TestClient) -> None:
    pdf_bytes = _make_test_pdf_bytes()
    upload_resp = client.post(
        "/api/documents/upload",
        files={"file": ("edge_caching.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload_resp.status_code == 201
    doc = upload_resp.json()["document"]
    assert doc["title"] == "Quantum Caching in Edge Inference"
    assert doc["page_count"] == 2
    assert doc["chunk_count"] >= 2
    assert doc["is_sample"] is False

    chunks_resp = client.get(f"/api/documents/{doc['id']}/chunks")
    assert chunks_resp.status_code == 200
    chunks = chunks_resp.json()["chunks"]
    assert any("adaptive eviction decreases tail latency" in c["text"].lower() for c in chunks)
    for c in chunks:
        x0, y0, x1, y1 = c["bbox"]
        assert 0.0 <= x0 < x1 <= 1.0
        assert 0.0 <= y0 < y1 <= 1.0

    # Delete the uploaded document and verify cleanup
    del_resp = client.delete(f"/api/documents/{doc['id']}")
    assert del_resp.status_code == 200
    assert del_resp.json() == {"deleted": True, "id": doc["id"]}
    assert not Path(doc["pdf_path"]).exists()

    # Subsequent reads return 404
    assert client.get(f"/api/documents/{doc['id']}/pdf").status_code == 404
    assert client.get(f"/api/documents/{doc['id']}/chunks").status_code == 404
    assert client.delete(f"/api/documents/{doc['id']}").status_code == 404


def test_invalid_non_pdf_upload_rejected(client: TestClient) -> None:
    resp = client.post(
        "/api/documents/upload",
        files={"file": ("notes.txt", b"This is plain text, not a PDF!", "text/plain")},
    )
    assert resp.status_code == 400
    assert "PDF" in resp.json()["detail"]


def test_hybrid_search_ranking(client: TestClient) -> None:
    docs = client.get("/api/documents").json()["documents"]
    sample_id = docs[0]["id"]
    store = client.app.state.store

    results = store.search_hybrid(sample_id, "Recall@5 94.8% P95 retrieval latency", top_k=5)
    assert len(results) == 5
    # Verify RRF metadata fields
    for r in results:
        assert "id" in r and "page" in r and "bbox" in r and "text" in r
        assert r["score"] > 0
        assert r["dense_rank"] is not None
    # Top result should be from page 1 (Abstract) or page 3 (Benchmark table/analysis)
    assert results[0]["page"] in {1, 3}
    assert any("94.8%" in r["text"] for r in results[:3])


def test_sse_chat_stream_and_base_url_validation(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    # Ensure extractive fallback mode (no external network call)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

    sample_id = client.get("/api/documents").json()["documents"][0]["id"]

    # Reject unsafe URL scheme
    bad_resp = client.post(
        "/api/chat/stream",
        json={
            "doc_id": sample_id,
            "query": "What is Recall@5?",
            "base_url": "file:///etc/passwd",
        },
    )
    assert bad_resp.status_code == 400

    # Valid SSE stream
    resp = client.post(
        "/api/chat/stream",
        json={
            "doc_id": sample_id,
            "query": "How does paged attention reduce KV-cache memory fragmentation?",
            "top_k": 4,
        },
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")

    events = _parse_sse(resp.text)
    event_names = [name for name, _ in events]
    assert event_names[0] == "retrieval"
    assert "token" in event_names
    assert "verification" in event_names
    assert event_names[-1] == "done"

    retrieval_payload = events[0][1]
    assert len(retrieval_payload["chunks"]) == 4

    token_text = "".join(payload["token"] for name, payload in events if name == "token")
    assert "[p." in token_text and "#" in token_text

    verification_payload = next(payload for name, payload in events if name == "verification")
    assert verification_payload["verified"] is True
    assert verification_payload["grounded_ratio"] == 1.0
    assert len(verification_payload["claims"]) >= 1

    done_payload = events[-1][1]
    assert done_payload["mode"] == "extractive"
    assert done_payload["answer"] == token_text


def test_studio_generate_all_modes(client: TestClient) -> None:
    sample_id = client.get("/api/documents").json()["documents"][0]["id"]

    for mode in ("summary", "flashcards", "outline"):
        resp = client.post(
            "/api/studio/generate",
            json={"doc_id": sample_id, "mode": mode},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["doc_id"] == sample_id
        assert data["mode"] == mode
        assert len(data["items"]) >= 3
        for item in data["items"]:
            assert 1 <= item["page"] <= 4
            assert item["chunk_id"]
            assert isinstance(item["bbox"], list) and len(item["bbox"]) == 4
            if mode == "summary":
                assert item["heading"] and item["text"]
            elif mode == "flashcards":
                assert item["question"] and item["answer"]
            elif mode == "outline":
                assert item["section"] and item["summary"]


def test_verifier_catches_polarity_flips_and_uncited_claims() -> None:
    chunks = [
        {
            "id": "doc1_c3",
            "chunk_index": 3,
            "page": 2,
            "bbox": [0.1, 0.2, 0.9, 0.3],
            "text": (
                "Paged KV management reduces peak GPU memory fragmentation by 64.2% "
                "and increases effective batch throughput by 2.4x."
            ),
        },
        {
            "id": "doc1_c7",
            "chunk_index": 7,
            "page": 3,
            "bbox": [0.1, 0.4, 0.9, 0.5],
            "text": "CiteLens increases Recall@5 from 71.4% to 94.8% on the SciPDF-1200 benchmark.",
        },
    ]

    # 1. Grounded & accurate answer passes
    good_answer = (
        "Paged KV management reduces peak GPU memory fragmentation by 64.2% [p.2 · #3]. "
        "CiteLens increases Recall@5 from 71.4% to 94.8% on SciPDF-1200 [p.3 · #7]."
    )
    res_good = verify_answer(good_answer, chunks)
    assert res_good["verified"] is True
    assert res_good["grounded_ratio"] == 1.0
    assert all(c["grounded"] for c in res_good["claims"])

    # 2. Negation flip caught
    neg_answer = "CiteLens does not increase Recall@5 on the SciPDF-1200 benchmark [p.3 · #7]."
    res_neg = verify_answer(neg_answer, chunks)
    assert res_neg["verified"] is False
    assert res_neg["claims"][0]["grounded"] is False
    assert "polarity" in res_neg["claims"][0]["reason"].lower()

    # 3. Directional antonym flip (decreases vs increases) caught
    dir_answer = "CiteLens decreases Recall@5 from 94.8% to 71.4% on the SciPDF-1200 benchmark [p.3 · #7]."
    res_dir = verify_answer(dir_answer, chunks)
    assert res_dir["verified"] is False
    assert res_dir["claims"][0]["grounded"] is False
    assert "polarity" in res_dir["claims"][0]["reason"].lower()

    # 4. Uncited claim caught
    uncited_answer = "CiteLens increases Recall@5 from 71.4% to 94.8% on the benchmark."
    res_uncited = verify_answer(uncited_answer, chunks)
    assert res_uncited["verified"] is False
    assert res_uncited["claims"][0]["grounded"] is False
    assert "citation" in res_uncited["claims"][0]["reason"].lower()


def test_hashed_ngram_fallback_embedder_works(tmp_path: Path) -> None:
    app = create_app(data_dir=tmp_path / "fallback_data", embedder=HashedNgramEmbedder())
    with TestClient(app) as tc:
        health = tc.get("/api/health").json()
        assert health["embedder"] == "hashed-ngram"
        doc_id = tc.get("/api/documents").json()["documents"][0]["id"]
        hits = app.state.store.search_hybrid(doc_id, "Reciprocal Rank Fusion BM25", top_k=3)
        assert len(hits) == 3
        assert any("reciprocal rank fusion" in h["text"].lower() for h in hits)


def test_validate_base_url_schemes_and_ssrf(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CITELENS_ALLOW_LOCAL_LLM", raising=False)
    assert validate_base_url("http://localhost:11434/v1/") == "http://localhost:11434/v1"
    assert validate_base_url("https://api.openai.com/v1") == "https://api.openai.com/v1"
    with pytest.raises(ValueError):
        validate_base_url("ftp://example.com/v1")
    with pytest.raises(ValueError):
        validate_base_url("file:///etc/hosts")
    # Cloud metadata & private IPs must be blocked
    with pytest.raises(ValueError):
        validate_base_url("http://169.254.169.254/latest/meta-data/")
    with pytest.raises(ValueError):
        validate_base_url("http://metadata.google.internal/computeMetadata/v1/")
    with pytest.raises(ValueError):
        validate_base_url("http://10.0.0.1:8080/v1")
    # Non-default localhost port blocked unless CITELENS_ALLOW_LOCAL_LLM=1
    with pytest.raises(ValueError):
        validate_base_url("http://127.0.0.1:9999/v1")
    monkeypatch.setenv("CITELENS_ALLOW_LOCAL_LLM", "1")
    assert validate_base_url("http://127.0.0.1:9999/v1/") == "http://127.0.0.1:9999/v1"
    # Cloud metadata stays blocked even with CITELENS_ALLOW_LOCAL_LLM=1
    with pytest.raises(ValueError):
        validate_base_url("http://169.254.169.254/latest/meta-data/")


def test_verifier_rejects_fabricated_stats_wrong_page_and_partial_fake_citations() -> None:
    chunks = [
        {
            "id": "doc1_c3",
            "chunk_index": 3,
            "page": 2,
            "bbox": [0.1, 0.2, 0.9, 0.3],
            "text": (
                "Paged KV management reduces peak GPU memory fragmentation by 64.2% "
                "and increases effective batch throughput by 2.4x."
            ),
        },
        {
            "id": "doc1_c7",
            "chunk_index": 7,
            "page": 3,
            "bbox": [0.1, 0.4, 0.9, 0.5],
            "text": "CiteLens increases Recall@5 from 71.4% to 94.8% on the SciPDF-1200 benchmark.",
        },
    ]

    # 1. Fabricated statistics rejected despite high lexical overlap & valid citation
    fab_answer = "CiteLens increases Recall@5 from 10.0% to 99.9% on the SciPDF-1200 benchmark [p.3 · #7]."
    res_fab = verify_answer(fab_answer, chunks)
    assert res_fab["verified"] is False
    assert res_fab["claims"][0]["grounded"] is False
    assert "numeric" in res_fab["claims"][0]["reason"].lower()

    # 2. Wrong page number rejected even when chunk ID exists
    wrong_page = "CiteLens increases Recall@5 from 71.4% to 94.8% on the SciPDF-1200 benchmark [p.9 · #7]."
    res_page = verify_answer(wrong_page, chunks)
    assert res_page["verified"] is False
    assert res_page["claims"][0]["grounded"] is False
    assert "page" in res_page["claims"][0]["reason"].lower()

    # 3. Partial fake citation (one valid + one nonexistent) rejected
    partial_fake = (
        "CiteLens increases Recall@5 from 71.4% to 94.8% on the SciPDF-1200 benchmark "
        "[p.3 · #7] [p.4 · #999]."
    )
    res_partial = verify_answer(partial_fake, chunks)
    assert res_partial["verified"] is False
    assert res_partial["claims"][0]["grounded"] is False
    assert "#999" in res_partial["claims"][0]["reason"]

    # 4. Directional flip on trade-off sentence (source has both reduces AND increases)
    tradeoff_flip = "Paged KV management increases peak GPU memory fragmentation by 64.2% [p.2 · #3]."
    res_flip = verify_answer(tradeoff_flip, chunks)
    assert res_flip["verified"] is False
    assert res_flip["claims"][0]["grounded"] is False
    assert "polarity" in res_flip["claims"][0]["reason"].lower()


def test_pdf_parser_title_none_metadata_and_two_column_safety(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Metadata returning {"title": None} must not crash with AttributeError
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_textbox(
        fitz.Rect(54, 60, 558, 160),
        "Fallback Title From Body\n"
        "This document tests graceful handling when PDF metadata title is None.",
        fontsize=11,
    )
    raw_pdf = doc.tobytes(deflate=True)
    doc.close()

    real_open = fitz.open

    class _NoneTitleDoc:
        def __init__(self, inner: fitz.Document) -> None:
            self._inner = inner

        @property
        def metadata(self) -> dict[str, Any]:
            return {"title": None}

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

        def __getitem__(self, idx: int) -> Any:
            return self._inner[idx]

    monkeypatch.setattr(fitz, "open", lambda *a, **kw: _NoneTitleDoc(real_open(*a, **kw)))
    parsed = parse_pdf_bytes(raw_pdf, filename="none_title_test.pdf")
    assert parsed.title
    assert len(parsed.chunks) >= 1

    # Restore fitz.open for 2-column test
    monkeypatch.setattr(fitz, "open", real_open)

    # 2. 2-column PDF: left column should be ordered before right column and not merged across columns
    doc2 = fitz.open()
    p = doc2.new_page(width=612, height=792)
    p.insert_textbox(fitz.Rect(40, 80, 280, 140), "Left column top paragraph about alpha models.", fontsize=10)
    p.insert_textbox(fitz.Rect(40, 220, 280, 280), "Left column bottom paragraph about beta results.", fontsize=10)
    p.insert_textbox(fitz.Rect(330, 80, 570, 140), "Right column top paragraph about gamma metrics.", fontsize=10)
    p.insert_textbox(fitz.Rect(330, 220, 570, 280), "Right column bottom paragraph about delta latency.", fontsize=10)
    two_col_bytes = doc2.tobytes(deflate=True)
    doc2.close()

    parsed2 = parse_pdf_bytes(two_col_bytes, filename="two_col.pdf")
    texts = [c.text for c in parsed2.chunks]
    # Ensure left and right columns are never merged into the same chunk
    for t in texts:
        assert not ("Left column" in t and "Right column" in t)
    # Left column chunks must appear before right column chunks
    left_indices = [i for i, t in enumerate(texts) if "Left column" in t]
    right_indices = [i for i, t in enumerate(texts) if "Right column" in t]
    assert left_indices and right_indices
    assert max(left_indices) < min(right_indices)


def test_custom_base_url_does_not_leak_server_openai_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-server-secret-do-not-leak")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

    captured_requests: list[dict[str, Any]] = []

    class _FakeStreamResp:
        def raise_for_status(self) -> None:
            return None

        async def __aenter__(self) -> "_FakeStreamResp":
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def aiter_lines(self):
            yield 'data: {"choices":[{"delta":{"content":"Hello [p.1 · #1]"}}]}'
            yield "data: [DONE]"

    class _FakeAsyncClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            captured_requests.append({"client_kwargs": kwargs})

        async def __aenter__(self) -> "_FakeAsyncClient":
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        def stream(self, method: str, url: str, headers: dict[str, str] | None = None, json: Any = None):
            captured_requests.append({"method": method, "url": url, "headers": dict(headers or {})})
            return _FakeStreamResp()

    monkeypatch.setattr(httpx, "AsyncClient", _FakeAsyncClient)

    chunks = [{"id": "d_c1", "chunk_index": 1, "page": 1, "text": "Hello world sample text."}]

    async def _run_case(base_url: str | None) -> None:
        mode, stream = await stream_chat_answer(
            "Say hello",
            chunks,
            base_url=base_url,
            api_key=None,
        )
        assert mode == "llm"
        out = [tok async for tok in stream]
        assert "".join(out) == "Hello [p.1 · #1]"

    # Case 1: Caller overrides base_url -> server OPENAI_API_KEY must NOT be sent
    asyncio.run(_run_case("http://localhost:11434/v1"))
    assert captured_requests[0]["client_kwargs"].get("follow_redirects") is False
    assert "Authorization" not in captured_requests[1]["headers"]

    # Case 2: Caller does NOT override base_url -> server OPENAI_API_KEY IS used
    captured_requests.clear()
    asyncio.run(_run_case(None))
    assert captured_requests[1]["headers"].get("Authorization") == "Bearer sk-server-secret-do-not-leak"


def test_context_telemetry_math_and_chat_emission(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

    system_prompt = "You are CiteLens, a rigorous research assistant."
    chunk_a = {
        "id": "d1_c0",
        "doc_id": "d1",
        "chunk_index": 0,
        "page": 1,
        "text": "Paged KV management reduces peak GPU memory fragmentation by 64.2%.",
    }
    chunk_b = {
        "id": "d1_c1",
        "doc_id": "d1",
        "chunk_index": 1,
        "page": 2,
        "text": "CiteLens improves Recall@5 to 94.8% on the SciPDF-1200 benchmark.",
    }
    history = [
        {"role": "user", "content": "What is Recall@5?"},
        {"role": "assistant", "content": "Recall@5 reaches 94.8% [p.2 · #1]."},
    ]
    query = "How does paged KV management reduce fragmentation?"

    # Pass a duplicate chunk to verify deduplication
    tel = compute_context_telemetry(
        system_prompt,
        [chunk_a, chunk_b, dict(chunk_a)],
        history,
        query,
        max_context_tokens=1000,
    )
    assert tel["system_tokens"] > 0
    assert tel["evidence_tokens"] > 0
    assert tel["history_tokens"] > 0
    assert tel["query_tokens"] > 0
    assert tel["total_tokens"] == (
        tel["system_tokens"]
        + tel["evidence_tokens"]
        + tel["history_tokens"]
        + tel["query_tokens"]
    )
    assert tel["max_context_tokens"] == 1000
    assert tel["utilization_pct"] == round((tel["total_tokens"] / 1000) * 100.0, 2)
    assert tel["deduped_chunks_count"] == 2
    assert tel["prefix_cache_stable"] is True
    assert tel["context_rot_risk"] == "low"

    # Medium and high context rot risk thresholds
    tel_med = compute_context_telemetry(
        system_prompt, [chunk_a, chunk_b], history, query, max_context_tokens=int(tel["total_tokens"] / 0.55)
    )
    assert tel_med["context_rot_risk"] == "medium"

    tel_high = compute_context_telemetry(
        system_prompt, [chunk_a, chunk_b], history, query, max_context_tokens=int(tel["total_tokens"] / 0.85)
    )
    assert tel_high["context_rot_risk"] == "high"

    # Volatile prefix (timestamp or embedded query) breaks KV-cache stability
    tel_unstable = compute_context_telemetry(
        f"Timestamp 2026-12-06T14:37:30Z {system_prompt}",
        [chunk_a],
        [],
        query,
    )
    assert tel_unstable["prefix_cache_stable"] is False

    # Verify /api/chat/stream emits context_telemetry
    sample_id = client.get("/api/documents").json()["documents"][0]["id"]
    resp = client.post(
        "/api/chat/stream",
        json={"doc_id": sample_id, "query": "What is Recall@5?", "top_k": 3},
    )
    assert resp.status_code == 200
    events = _parse_sse(resp.text)
    tel_events = [payload for name, payload in events if name == "context_telemetry"]
    assert len(tel_events) == 1
    chat_tel = tel_events[0]
    assert chat_tel["total_tokens"] == (
        chat_tel["system_tokens"]
        + chat_tel["evidence_tokens"]
        + chat_tel["history_tokens"]
        + chat_tel["query_tokens"]
    )
    assert chat_tel["deduped_chunks_count"] == 3
    assert chat_tel["prefix_cache_stable"] is True


def test_research_stream_single_doc_and_clamping(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

    sample_id = client.get("/api/documents").json()["documents"][0]["id"]

    # SSRF guard on llm_base_url
    bad_ssrf = client.post(
        "/api/research/stream",
        json={
            "doc_id": sample_id,
            "query": "Explain paged attention",
            "llm_base_url": "http://169.254.169.254/latest/meta-data/",
        },
    )
    assert bad_ssrf.status_code == 400

    # Missing doc_id when scope='current'
    missing_doc = client.post(
        "/api/research/stream",
        json={"query": "Explain paged attention", "scope": "current"},
    )
    assert missing_doc.status_code == 400

    # Valid multi-hop research stream (max_subqueries=9 clamped to 4)
    resp = client.post(
        "/api/research/stream",
        json={
            "doc_id": sample_id,
            "query": "How does paged attention reduce memory fragmentation and improve Recall@5?",
            "scope": "current",
            "max_subqueries": 9,
            "top_k_per_hop": 3,
        },
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")

    events = _parse_sse(resp.text)
    event_names = [name for name, _ in events]
    assert event_names[0] == "plan"
    assert event_names.count("hop") == 4
    assert "retrieval" in event_names
    assert "context_telemetry" in event_names
    assert "token" in event_names
    assert "verification" in event_names
    assert event_names[-1] == "done"

    plan_payload = events[0][1]
    assert len(plan_payload["sub_queries"]) == 4
    assert plan_payload["planner_mode"] == "deterministic"

    hop_payloads = [payload for name, payload in events if name == "hop"]
    assert [h["hop_index"] for h in hop_payloads] == [1, 2, 3, 4]
    for h in hop_payloads:
        assert h["hits_count"] >= 1
        assert h["new_unique_chunks"] >= 0
        assert h["latency_ms"] >= 0.0

    retrieval_payload = next(payload for name, payload in events if name == "retrieval")
    chunks = retrieval_payload["chunks"]
    assert len(chunks) >= 3
    for ch in chunks:
        assert ch["doc_id"] == sample_id
        assert ch["doc_title"]
        assert 1 <= ch["page"] <= 4
        assert len(ch["bbox"]) == 4

    tel_payload = next(payload for name, payload in events if name == "context_telemetry")
    assert tel_payload["deduped_chunks_count"] == len(chunks)
    assert tel_payload["context_rot_risk"] in {"low", "medium", "high"}

    token_text = "".join(payload["token"] for name, payload in events if name == "token")
    assert "### " in token_text
    assert "[p." in token_text and "#" in token_text

    verification_payload = next(payload for name, payload in events if name == "verification")
    assert verification_payload["verified"] is True
    assert verification_payload["grounded_ratio"] == 1.0

    done_payload = events[-1][1]
    assert done_payload["answer"] == token_text
    assert done_payload["hops_completed"] == 4
    assert done_payload["unique_sources"] == len(chunks)
    assert done_payload["llm_mode"] == "extractive"
    assert done_payload["latency_ms"] >= 0.0


def test_multi_doc_hybrid_search_and_research_scope_all(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

    sample_id = client.get("/api/documents").json()["documents"][0]["id"]
    upload_resp = client.post(
        "/api/documents/upload",
        files={"file": ("edge_caching.pdf", _make_test_pdf_bytes(), "application/pdf")},
    )
    assert upload_resp.status_code == 201
    second_doc = upload_resp.json()["document"]
    second_id = second_doc["id"]

    store = client.app.state.store

    # Search across ALL documents
    all_hits = store.search_hybrid_multi(
        "adaptive SRAM caching tail latency and Recall@5 paged KV management",
        doc_ids=None,
        top_k=8,
    )
    assert len(all_hits) >= 4
    hit_doc_ids = {h["doc_id"] for h in all_hits}
    assert sample_id in hit_doc_ids
    assert second_id in hit_doc_ids
    for h in all_hits:
        assert h["doc_title"]
        assert "id" in h and "page" in h and "bbox" in h and "score" in h
        assert "bm25_rank" in h and "dense_rank" in h

    # Search restricted to second_id only
    only_second = store.search_hybrid_multi("SRAM caching tail latency", doc_ids=[second_id], top_k=4)
    assert len(only_second) >= 2
    assert all(h["doc_id"] == second_id for h in only_second)
    assert all(h["doc_title"] == "Quantum Caching in Edge Inference" for h in only_second)

    # Research stream with scope="all"
    resp = client.post(
        "/api/research/stream",
        json={
            "query": "Compare adaptive SRAM caching tail latency with paged KV memory fragmentation",
            "scope": "all",
            "max_subqueries": 2,
            "top_k_per_hop": 4,
        },
    )
    assert resp.status_code == 200
    events = _parse_sse(resp.text)
    retrieval_chunks = next(payload["chunks"] for name, payload in events if name == "retrieval")
    retrieved_docs = {c["doc_id"] for c in retrieval_chunks}
    assert sample_id in retrieved_docs
    assert second_id in retrieved_docs

    verification = next(payload for name, payload in events if name == "verification")
    assert verification["verified"] is True
    assert verification["grounded_ratio"] == 1.0


def test_mcp_config_and_stdio_server_tools(client: TestClient, tmp_path: Path) -> None:
    # 1. GET /api/mcp/config
    cfg_resp = client.get("/api/mcp/config")
    assert cfg_resp.status_code == 200
    cfg = cfg_resp.json()
    assert "mcpServers" in cfg
    assert "citelens" in cfg["mcpServers"]
    entry = cfg["mcpServers"]["citelens"]
    assert entry["args"] == ["-m", "citelens.mcp_server"]
    assert "PYTHONPATH" in entry["env"]
    assert "CITELENS_DATA_DIR" in entry["env"]

    # 2. Native MCP stdio JSON-RPC 2.0 server
    store = CiteLensStore(data_dir=tmp_path / "mcp_data", embedder=HashedNgramEmbedder())
    server = CiteLensMCPServer(store=store)
    sample_id = store.list_documents()[0]["id"]

    rpc_requests = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2024-11-05", "clientInfo": {"name": "pytest", "version": "1.0"}},
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "list_papers", "arguments": {}},
        },
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "search_papers",
                "arguments": {"query": "Recall@5 94.8% SciPDF-1200", "doc_id": sample_id, "top_k": 3},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "verify_claim",
                "arguments": {
                    "doc_id": sample_id,
                    "claim": "CiteLens increases Recall@5 from 71.4% to 94.8% and sustains a P95 retrieval latency of 18.4 ms.",
                },
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "verify_claim",
                "arguments": {
                    "doc_id": sample_id,
                    "claim": "CiteLens decreases Recall@5 to 12.3%.",
                },
            },
        },
    ]

    stdin_buf = io.StringIO("\n".join(json.dumps(r) for r in rpc_requests) + "\n")
    stdout_buf = io.StringIO()
    server.run_stdio(stdin=stdin_buf, stdout=stdout_buf)

    responses = [json.loads(line) for line in stdout_buf.getvalue().splitlines() if line.strip()]
    # notifications/initialized produces no response -> 6 responses total
    assert len(responses) == 6
    by_id = {r["id"]: r["result"] for r in responses}

    # initialize
    assert by_id[1]["serverInfo"]["name"] == "citelens"
    assert "tools" in by_id[1]["capabilities"]

    # tools/list
    tool_names = [t["name"] for t in by_id[2]["tools"]]
    assert tool_names == ["list_papers", "search_papers", "verify_claim"]

    # list_papers
    papers_res = by_id[3]["structuredContent"]
    assert by_id[3]["isError"] is False
    assert papers_res["count"] == 1
    assert papers_res["papers"][0]["id"] == sample_id

    # search_papers
    search_res = by_id[4]["structuredContent"]
    assert by_id[4]["isError"] is False
    assert search_res["count"] == 3
    for hit in search_res["results"]:
        assert hit["doc_id"] == sample_id
        assert 1 <= hit["page"] <= 4
        x0, y0, x1, y1 = hit["bbox"]
        assert 0.0 <= x0 < x1 <= 1.0
        assert 0.0 <= y0 < y1 <= 1.0

    # verify_claim (grounded)
    verify_ok = by_id[5]["structuredContent"]
    assert by_id[5]["isError"] is False
    assert verify_ok["verified"] is True
    assert verify_ok["grounded_ratio"] == 1.0
    assert verify_ok["matched_chunk"] is not None

    # verify_claim (fabricated number + polarity flip)
    verify_bad = by_id[6]["structuredContent"]
    assert by_id[6]["isError"] is False
    assert verify_bad["verified"] is False
    assert verify_bad["grounded_ratio"] == 0.0


def test_ssrf_ipv4_mapped_ipv6_and_fail_closed_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CITELENS_ALLOW_LOCAL_LLM", raising=False)

    # IPv4-mapped IPv6 metadata & private addresses must be blocked
    with pytest.raises(ValueError):
        validate_base_url("http://[::ffff:169.254.169.254]/latest/meta-data/")
    with pytest.raises(ValueError):
        validate_base_url("http://[::ffff:10.0.0.1]:8080/v1")
    with pytest.raises(ValueError):
        validate_base_url("http://[::ffff:127.0.0.1]:9999/v1")

    # DNS failure must fail closed (raise ValueError instead of passing through)
    def _raise_gaierror(*_args: Any, **_kwargs: Any) -> Any:
        raise socket.gaierror("Name or service not known")

    monkeypatch.setattr(socket, "getaddrinfo", _raise_gaierror)
    with pytest.raises(ValueError, match="Could not resolve host"):
        validate_base_url("https://unresolvable.invalid.example/v1")


def test_verifier_rejects_ambiguous_numeric_citation_in_multi_doc() -> None:
    multi_doc_chunks = [
        {
            "id": "docA_c0",
            "doc_id": "docA",
            "chunk_index": 0,
            "page": 1,
            "text": "Paged KV management reduces peak GPU memory fragmentation by 64.2%.",
        },
        {
            "id": "docB_c0",
            "doc_id": "docB",
            "chunk_index": 0,
            "page": 1,
            "text": "Adaptive SRAM caching reduces tail latency by 42% on mobile NPUs.",
        },
    ]

    # Bare numeric #0 is ambiguous across docA and docB -> must be rejected
    ambiguous_answer = "Paged KV management reduces peak GPU memory fragmentation by 64.2% [p.1 · #0]."
    res_ambig = verify_answer(ambiguous_answer, multi_doc_chunks)
    assert res_ambig["verified"] is False
    assert res_ambig["claims"][0]["grounded"] is False
    assert "ambiguous numeric citation" in res_ambig["claims"][0]["reason"].lower()

    # Full chunk ID resolves unambiguously -> verified
    full_id_answer = "Paged KV management reduces peak GPU memory fragmentation by 64.2% [p.1 · #docA_c0]."
    res_ok = verify_answer(full_id_answer, multi_doc_chunks)
    assert res_ok["verified"] is True
    assert res_ok["grounded_ratio"] == 1.0


def test_research_per_hop_reservation_prevents_rrf_starvation_and_query_ordering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

    # 1. User topic terms appear BEFORE aspect keywords in deterministic decomposition
    sub_qs = decompose_query_deterministic("PagedAttention KV cache fragmentation", max_subqueries=3)
    assert len(sub_qs) == 3
    for sq in sub_qs:
        assert sq.startswith("PagedAttention KV cache fragmentation")

    # 2. Per-hop top-1 reservation prevents generic shared chunks from starving hop-4's unique top-1
    shared_chunks = [
        {
            "id": f"doc1_c{i}",
            "doc_id": "doc1",
            "doc_title": "Synthetic Paper",
            "chunk_index": i,
            "page": 1,
            "bbox": [0.1, 0.1, 0.9, 0.2],
            "text": f"Generic abstract passage {i} repeated across hops.",
            "score": 0.05,
        }
        for i in range(12)
    ]
    rare_hop4_top1 = {
        "id": "doc1_c99",
        "doc_id": "doc1",
        "doc_title": "Synthetic Paper",
        "chunk_index": 99,
        "page": 4,
        "bbox": [0.1, 0.5, 0.9, 0.6],
        "text": "Critical limitation: overhead reaches 11.5% when batch size exceeds 128.",
        "score": 0.04,
    }

    class _StarvationStore:
        def __init__(self) -> None:
            self.hop_calls = 0

        def search_hybrid(self, doc_id: str, query: str, top_k: int) -> list[dict[str, Any]]:
            self.hop_calls += 1
            if self.hop_calls <= 3:
                # Hops 1-3 all return the exact same 12 generic chunks, giving them 3x RRF score
                return list(shared_chunks[:top_k])
            # Hop 4 returns rare_hop4_top1 at rank 1 (only 1x RRF score) + 11 generic chunks
            return [rare_hop4_top1] + list(shared_chunks[: max(0, top_k - 1)])

    async def _collect() -> list[tuple[str, dict[str, Any]]]:
        evts: list[tuple[str, dict[str, Any]]] = []
        async for item in execute_research_pipeline(
            _StarvationStore(),  # type: ignore[arg-type]
            query="Analyze limitations and overhead",
            doc_id="doc1",
            scope="current",
            max_subqueries=4,
            top_k_per_hop=12,
        ):
            evts.append(item)
        return evts

    events = asyncio.run(_collect())
    retrieval_chunks = next(payload["chunks"] for name, payload in events if name == "retrieval")
    retrieved_ids = {c["id"] for c in retrieval_chunks}
    assert len(retrieval_chunks) == 12
    assert "doc1_c99" in retrieved_ids

    # 3. Context telemetry reflects high rot risk when > 10 chunks are pooled
    tel = next(payload for name, payload in events if name == "context_telemetry")
    assert tel["deduped_chunks_count"] == 12
    assert tel["context_rot_risk"] == "high"

    # 4. Deduplicate LLM-generated sub-queries case-insensitively
    class _FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "sub_queries": [
                                        "How does KV paging work?",
                                        "how does kv paging work",
                                        "What are the Recall@5 benchmarks?",
                                    ]
                                }
                            )
                        }
                    }
                ]
            }

    class _FakeClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> "_FakeClient":
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def post(self, *args: Any, **kwargs: Any) -> _FakeResp:
            return _FakeResp()

    monkeypatch.setattr(httpx, "AsyncClient", _FakeClient)
    deduped, mode = asyncio.run(
        plan_subqueries("KV paging", max_subqueries=3, base_url="http://localhost:11434/v1")
    )
    assert mode == "llm"
    assert deduped == ["How does KV paging work?", "What are the Recall@5 benchmarks?"]


def test_mcp_config_tools_catalog_and_stdio_runtime_error_resilience(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. GET /api/mcp/config includes the real tools catalog
    cfg = client.get("/api/mcp/config").json()
    assert "tools" in cfg
    tools = cfg["tools"]
    assert [t["name"] for t in tools] == ["list_papers", "search_papers", "verify_claim"]
    assert all(isinstance(t["description"], str) and len(t["description"]) > 10 for t in tools)

    # 2. Runtime error in handle_message returns JSON-RPC -32603 without crashing run_stdio
    store = CiteLensStore(data_dir=tmp_path / "mcp_err_data", embedder=HashedNgramEmbedder())
    server = CiteLensMCPServer(store=store)

    def _boom() -> list[dict[str, Any]]:
        raise RuntimeError("SQLite database is locked")

    monkeypatch.setattr(store, "list_documents", _boom)

    requests_lines = [
        json.dumps([1, 2, 3]),  # non-dict -> -32600
        json.dumps({"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": "not-a-dict"}),  # -32602
        json.dumps({"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "list_papers", "arguments": {}}}),  # raises -> -32603
        json.dumps({"jsonrpc": "2.0", "id": 12, "method": "ping"}),  # server still alive!
    ]
    stdin_buf = io.StringIO("\n".join(requests_lines) + "\n")
    stdout_buf = io.StringIO()
    server.run_stdio(stdin=stdin_buf, stdout=stdout_buf)

    responses = [json.loads(line) for line in stdout_buf.getvalue().splitlines() if line.strip()]
    assert len(responses) == 4
    assert responses[0]["error"]["code"] == -32600
    assert responses[1]["id"] == 10 and responses[1]["error"]["code"] == -32602
    assert responses[2]["id"] == 11 and responses[2]["error"]["code"] == -32603
    assert responses[3] == {"jsonrpc": "2.0", "id": 12, "result": {}}


def test_chat_stream_emits_error_event_on_llm_failure(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    sample_id = client.get("/api/documents").json()["documents"][0]["id"]

    async def _failing_stream_chat(*_args: Any, **_kwargs: Any):
        async def _gen():
            yield "partial"
            raise RuntimeError("upstream connection reset")

        return "llm", _gen()

    monkeypatch.setattr("citelens.main.stream_chat_answer", _failing_stream_chat)
    resp = client.post(
        "/api/chat/stream",
        json={"doc_id": sample_id, "query": "What is Recall@5?", "top_k": 3},
    )
    assert resp.status_code == 200
    events = _parse_sse(resp.text)
    event_names = [name for name, _ in events]
    assert "error" in event_names
    assert "done" not in event_names
    assert "verification" not in event_names
