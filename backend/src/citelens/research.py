"""Agentic Deep Research Engine: query decomposition, multi-hop retrieval, and grounded synthesis."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import AsyncIterator
from typing import Any, Literal

import httpx
from starlette.concurrency import run_in_threadpool

from .context_meter import compute_context_telemetry
from .llm import _extract_relevant_sentences, _query_terms, resolve_llm_config
from .store import RRF_K, CiteLensStore
from .verifier import verify_answer

logger = logging.getLogger(__name__)

RESEARCH_SYSTEM_PROMPT = (
    "You are CiteLens Deep Research, an autonomous academic research synthesizer. "
    "Write a structured multi-section Markdown report with a '###' heading for each sub-question. "
    "Use ONLY the provided PDF source passages. Every substantive sentence MUST end with an inline "
    "citation matching the exact passage label shown above each passage (e.g. [p.2 · #5] or "
    "[p.2 · #docid_c5]). Never fabricate numbers, never invert empirical results, and explicitly "
    "note any gaps not covered by the passages."
)

PLANNER_SYSTEM_PROMPT = (
    "You decompose a complex research question into focused sub-questions for multi-hop PDF retrieval. "
    "Return ONLY valid JSON matching the schema: {\"sub_queries\": [\"...\"]}. "
    "Each sub-query must be a concise, self-contained question covering distinct aspects such as "
    "mechanism/architecture, empirical benchmarks/numbers, and limitations/trade-offs."
)


def clamp_subqueries(max_subqueries: int) -> int:
    return max(1, min(4, int(max_subqueries)))


def _extract_topic_phrase(query: str) -> str:
    cleaned = re.sub(r"\s+", " ", query.strip()).rstrip("?!.")
    if not cleaned:
        return "the proposed approach"
    return cleaned


def decompose_query_deterministic(query: str, max_subqueries: int = 3) -> list[str]:
    """Deterministic aspect decomposition covering mechanism, benchmarks, and limitations."""
    n = clamp_subqueries(max_subqueries)
    topic = _extract_topic_phrase(query)
    templates = [
        f"What is the core architecture, mechanism, and methodology for: {topic}?",
        f"What empirical benchmarks, quantitative metrics, and experimental results are reported for: {topic}?",
        f"What limitations, trade-offs, overhead, or constraints are discussed regarding: {topic}?",
        f"How does this approach compare to baselines and what implementation details are specified for: {topic}?",
    ]
    return templates[:n]


async def plan_subqueries(
    query: str,
    max_subqueries: int = 3,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
) -> tuple[list[str], str]:
    """Decompose query via LLM (strict JSON schema + fallback) or deterministic aspect planner."""
    n = clamp_subqueries(max_subqueries)
    use_remote, endpoint_base, resolved_key, resolved_model = resolve_llm_config(
        api_key=api_key,
        base_url=base_url,
        model=model,
    )

    if not use_remote:
        return decompose_query_deterministic(query, n), "deterministic"

    url = f"{endpoint_base}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if resolved_key:
        headers["Authorization"] = f"Bearer {resolved_key}"

    payload = {
        "model": resolved_model,
        "temperature": 0.1,
        "messages": [
            {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Decompose this research query into exactly {n} focused sub-questions.\n"
                    f"Query: {query}\n"
                    f"Return JSON: {{\"sub_queries\": [...]}}"
                ),
            },
        ],
    }

    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(20.0, connect=8.0),
            follow_redirects=False,
        ) as client:
            resp = await client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
            content = (
                ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            ).strip()
            # Strip optional markdown code fences
            content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.IGNORECASE).strip()
            parsed = json.loads(content)
            raw_list = parsed.get("sub_queries") if isinstance(parsed, dict) else parsed
            if isinstance(raw_list, list):
                cleaned = [str(item).strip() for item in raw_list if str(item).strip()]
                if cleaned:
                    return cleaned[:n], "llm"
    except Exception:
        logger.warning("LLM subquery planner failed; falling back to deterministic decomposition.", exc_info=True)

    return decompose_query_deterministic(query, n), "deterministic"


def _format_citation_tag(chunk: dict[str, Any], *, multi_doc: bool) -> str:
    page = chunk["page"]
    ref = chunk["id"] if multi_doc else chunk["chunk_index"]
    return f"[p.{page} · #{ref}]"


def _build_research_context_block(chunks: list[dict[str, Any]], *, multi_doc: bool) -> str:
    blocks: list[str] = []
    for ch in chunks:
        tag = _format_citation_tag(ch, multi_doc=multi_doc)
        if multi_doc and ch.get("doc_title"):
            header = f"{tag} ({ch['doc_title']})"
        else:
            header = tag
        blocks.append(f"{header}\n{ch['text']}")
    return "\n\n".join(blocks)


def synthesize_extractive_research_report(
    query: str,
    hop_results: list[dict[str, Any]],
    pooled_chunks: list[dict[str, Any]],
    *,
    multi_doc: bool = False,
) -> str:
    """Build a structured multi-section Markdown report grounded 100% in retrieved PDF passages."""
    if not pooled_chunks:
        return "No relevant passages were found across the selected documents for this research query."

    sections: list[str] = ["## Deep Research Synthesis"]
    global_seen: set[str] = set()
    pooled_ids = {ch["id"] for ch in pooled_chunks}

    for hop in hop_results:
        sub_query = hop["sub_query"]
        hop_chunks = [ch for ch in hop["chunks"] if ch["id"] in pooled_ids] or pooled_chunks
        q_terms = _query_terms(sub_query) | _query_terms(query)

        bullets: list[str] = []
        for ch in hop_chunks[:3]:
            cite = _format_citation_tag(ch, multi_doc=multi_doc)
            sents = _extract_relevant_sentences(ch["text"], q_terms, max_sentences=2)
            for sent in sents:
                norm = sent.lower().strip()
                if norm in global_seen:
                    continue
                global_seen.add(norm)
                cleaned = sent.rstrip()
                if not cleaned.endswith((".", "!", "?")):
                    cleaned += "."
                bullets.append(f"- {cleaned} {cite}")
                if len(bullets) >= 2:
                    break
            if len(bullets) >= 2:
                break

        # If all sentences in this hop were already used in earlier sections, cite best matching chunk directly
        if not bullets and hop_chunks:
            best = hop_chunks[0]
            cite = _format_citation_tag(best, multi_doc=multi_doc)
            sents = _extract_relevant_sentences(best["text"], q_terms, max_sentences=1)
            sent = (sents[0] if sents else best["text"].strip()).rstrip()
            if not sent.endswith((".", "!", "?")):
                sent += "."
            bullets.append(f"- {sent} {cite}")

        sections.append(f"### {sub_query}\n\n" + "\n".join(bullets))

    return "\n\n".join(sections)


async def stream_research_synthesis(
    query: str,
    sub_queries: list[str],
    hop_results: list[dict[str, Any]],
    pooled_chunks: list[dict[str, Any]],
    *,
    multi_doc: bool = False,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
) -> tuple[str, AsyncIterator[str]]:
    """Stream a structured multi-section research report via LLM or extractive fallback."""
    use_remote, endpoint_base, resolved_key, resolved_model = resolve_llm_config(
        api_key=api_key,
        base_url=base_url,
        model=model,
    )

    if not use_remote:
        report = synthesize_extractive_research_report(
            query,
            hop_results,
            pooled_chunks,
            multi_doc=multi_doc,
        )

        async def _extractive_stream() -> AsyncIterator[str]:
            for piece in re.findall(r"\S+\s*|\n+", report):
                yield piece
                await asyncio.sleep(0)

        return "extractive", _extractive_stream()

    url = f"{endpoint_base}/chat/completions"
    context_block = _build_research_context_block(pooled_chunks, multi_doc=multi_doc)
    sub_list = "\n".join(f"{idx}. {sq}" for idx, sq in enumerate(sub_queries, start=1))

    messages = [
        {"role": "system", "content": RESEARCH_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Research Question: {query}\n\n"
                f"Sub-Questions to Address (use one '###' section per sub-question):\n{sub_list}\n\n"
                f"Source Passages:\n\n{context_block}"
            ),
        },
    ]

    headers = {"Content-Type": "application/json"}
    if resolved_key:
        headers["Authorization"] = f"Bearer {resolved_key}"

    payload = {
        "model": resolved_model,
        "messages": messages,
        "temperature": 0.1,
        "stream": True,
    }

    async def _remote_stream() -> AsyncIterator[str]:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(90.0, connect=10.0),
            follow_redirects=False,
        ) as client:
            async with client.stream("POST", url, headers=headers, json=payload) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[len("data:") :].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        evt = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    choices = evt.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    token = delta.get("content")
                    if token:
                        yield token

    return "llm", _remote_stream()


async def execute_research_pipeline(
    store: CiteLensStore,
    *,
    query: str,
    doc_id: str | None = None,
    scope: Literal["current", "all"] = "current",
    max_subqueries: int = 3,
    top_k_per_hop: int = 4,
    llm_base_url: str | None = None,
    llm_api_key: str | None = None,
    llm_model: str | None = None,
) -> AsyncIterator[tuple[str, dict[str, Any]]]:
    """Run the full multi-hop agentic research pipeline and yield (event_name, payload) pairs."""
    start_ts = time.perf_counter()
    clamped_subqueries = clamp_subqueries(max_subqueries)
    clamped_top_k = max(1, min(12, int(top_k_per_hop)))

    # 1. Plan sub-questions
    sub_queries, planner_mode = await plan_subqueries(
        query,
        clamped_subqueries,
        api_key=llm_api_key,
        base_url=llm_base_url,
        model=llm_model,
    )
    yield (
        "plan",
        {
            "query": query,
            "scope": scope,
            "doc_id": doc_id,
            "sub_queries": sub_queries,
            "planner_mode": planner_mode,
        },
    )

    # 2. Multi-hop retrieval & cross-hop RRF deduplication
    pooled_by_id: dict[str, dict[str, Any]] = {}
    pooled_scores: dict[str, float] = {}
    hop_results: list[dict[str, Any]] = []

    for hop_idx, sub_q in enumerate(sub_queries, start=1):
        hop_start = time.perf_counter()
        if scope == "all":
            hits = await run_in_threadpool(
                store.search_hybrid_multi,
                sub_q,
                None,
                clamped_top_k,
            )
        else:
            assert doc_id is not None
            hits = await run_in_threadpool(
                store.search_hybrid,
                doc_id,
                sub_q,
                clamped_top_k,
            )
        hop_ms = round((time.perf_counter() - hop_start) * 1000.0, 2)

        new_unique = 0
        for rank, ch in enumerate(hits, start=1):
            cid = ch["id"]
            if cid not in pooled_by_id:
                pooled_by_id[cid] = dict(ch)
                pooled_scores[cid] = 0.0
                new_unique += 1
            pooled_scores[cid] += 1.0 / (RRF_K + rank)

        hop_results.append({"hop_index": hop_idx, "sub_query": sub_q, "chunks": hits})
        yield (
            "hop",
            {
                "hop_index": hop_idx,
                "sub_query": sub_q,
                "hits_count": len(hits),
                "new_unique_chunks": new_unique,
                "latency_ms": hop_ms,
            },
        )

    # 3. Final deduplicated, RRF-ranked evidence pool
    final_chunks: list[dict[str, Any]] = []
    for cid, ch in pooled_by_id.items():
        merged = dict(ch)
        merged["score"] = round(pooled_scores[cid], 6)
        final_chunks.append(merged)

    final_chunks.sort(key=lambda item: (-item["score"], item["doc_id"], item["chunk_index"]))
    max_pool = min(12, max(clamped_top_k * len(sub_queries), 8))
    final_chunks = final_chunks[:max_pool]

    yield (
        "retrieval",
        {
            "scope": scope,
            "doc_id": doc_id,
            "chunks": final_chunks,
        },
    )

    # 4. Context Engineering Telemetry
    telemetry = compute_context_telemetry(
        RESEARCH_SYSTEM_PROMPT,
        final_chunks,
        [],
        query,
    )
    yield ("context_telemetry", telemetry)

    # 5. Stream structured multi-section research report
    distinct_docs = {c["doc_id"] for c in final_chunks}
    multi_doc = scope == "all" and len(distinct_docs) > 1

    llm_mode, token_stream = await stream_research_synthesis(
        query,
        sub_queries,
        hop_results,
        final_chunks,
        multi_doc=multi_doc,
        api_key=llm_api_key,
        base_url=llm_base_url,
        model=llm_model,
    )

    tokens: list[str] = []
    try:
        async for tok in token_stream:
            tokens.append(tok)
            yield ("token", {"token": tok})
    except Exception:
        logger.exception("Research LLM synthesis stream failed for scope=%s doc_id=%s", scope, doc_id)
        err_msg = "\n\n[LLM synthesis stream failed; please check model settings.]"
        tokens.append(err_msg)
        yield ("token", {"token": err_msg})

    full_answer = "".join(tokens)

    # 6. Claim-level verification
    verification = verify_answer(full_answer, final_chunks)
    yield ("verification", verification)

    # 7. Done event
    total_ms = round((time.perf_counter() - start_ts) * 1000.0, 2)
    yield (
        "done",
        {
            "answer": full_answer,
            "latency_ms": total_ms,
            "hops_completed": len(sub_queries),
            "unique_sources": len(final_chunks),
            "llm_mode": llm_mode,
            "verification": verification,
        },
    )
