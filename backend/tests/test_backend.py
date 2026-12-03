"""Comprehensive backend test suite for CiteLens."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import fitz
import httpx
import pytest
from fastapi.testclient import TestClient

from citelens.llm import stream_chat_answer, validate_base_url
from citelens.main import create_app
from citelens.pdf_parser import parse_pdf_bytes
from citelens.sample_pdf import SAMPLE_FILENAME
from citelens.store import HashedNgramEmbedder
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
