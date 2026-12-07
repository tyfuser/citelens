"""Deterministic Context Engineering Telemetry: token budgeting & context-rot estimation."""

from __future__ import annotations

import math
import re
from typing import Any

_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]")
_VOLATILE_PREFIX_PATTERN = re.compile(
    r"\b\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}|\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
    re.IGNORECASE,
)


def estimate_tokens(text: str | None) -> int:
    """Deterministic zero-dependency subword token estimator."""
    if not text:
        return 0
    cleaned = text.strip()
    if not cleaned:
        return 0
    total = 0
    for tok in _TOKEN_PATTERN.findall(cleaned):
        if tok[0].isalnum():
            total += 1 if len(tok) <= 6 else math.ceil(len(tok) / 4)
        else:
            total += 1
    return total


def _dedupe_chunks(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    unique: list[dict[str, Any]] = []
    seen: set[str] = set()
    for idx, ch in enumerate(chunks):
        cid = ch.get("id")
        if cid:
            key = f"id:{cid}"
        elif ch.get("doc_id") is not None and ch.get("chunk_index") is not None:
            key = f"doc:{ch['doc_id']}:{ch['chunk_index']}"
        else:
            key = f"text:{ch.get('text', '')}:{idx}"
        if key not in seen:
            seen.add(key)
            unique.append(ch)
    return unique


def _is_prefix_cache_stable(system_prompt: str, query: str) -> bool:
    """Check whether the prompt prefix is static and KV-cache friendly."""
    sys_clean = (system_prompt or "").strip()
    if not sys_clean:
        return False
    if _VOLATILE_PREFIX_PATTERN.search(sys_clean):
        return False
    q_clean = (query or "").strip()
    if len(q_clean) >= 12 and q_clean in sys_clean:
        return False
    return True


def compute_context_telemetry(
    system_prompt: str,
    chunks: list[dict[str, Any]],
    history: list[dict[str, Any]] | None,
    query: str,
    max_context_tokens: int = 8192,
    extra_text: str | None = None,
) -> dict[str, Any]:
    """Compute exact token budget breakdown, KV-cache prefix stability, and context-rot risk."""
    max_ctx = max(1, int(max_context_tokens))
    unique_chunks = _dedupe_chunks(chunks or [])

    system_tokens = estimate_tokens(system_prompt)

    evidence_tokens = 0
    for ch in unique_chunks:
        page = ch.get("page", 1)
        ref = ch.get("chunk_index", ch.get("id", 0))
        header = f"[p.{page} · #{ref}]"
        evidence_tokens += estimate_tokens(header) + estimate_tokens(str(ch.get("text", "")))

    history_tokens = 0
    for turn in (history or []):
        if isinstance(turn, dict):
            content = str(turn.get("content", ""))
            role = str(turn.get("role", ""))
        else:
            content = str(getattr(turn, "content", ""))
            role = str(getattr(turn, "role", ""))
        if content.strip():
            history_tokens += estimate_tokens(role) + estimate_tokens(content)

    query_tokens = estimate_tokens(query) + estimate_tokens(extra_text)
    total_tokens = system_tokens + evidence_tokens + history_tokens + query_tokens
    utilization_pct = round((total_tokens / max_ctx) * 100.0, 2)
    deduped_chunks_count = len(unique_chunks)
    prefix_cache_stable = _is_prefix_cache_stable(system_prompt, query)

    if utilization_pct > 70.0 or deduped_chunks_count > 10:
        context_rot_risk = "high"
    elif utilization_pct > 45.0 or deduped_chunks_count > 6:
        context_rot_risk = "medium"
    else:
        context_rot_risk = "low"

    return {
        "system_tokens": system_tokens,
        "evidence_tokens": evidence_tokens,
        "history_tokens": history_tokens,
        "query_tokens": query_tokens,
        "total_tokens": total_tokens,
        "max_context_tokens": max_ctx,
        "utilization_pct": utilization_pct,
        "deduped_chunks_count": deduped_chunks_count,
        "prefix_cache_stable": prefix_cache_stable,
        "context_rot_risk": context_rot_risk,
    }
