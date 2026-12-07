"""LLM streaming (OpenAI-compatible + extractive fallback) and Studio generation."""

from __future__ import annotations

import asyncio
import ipaddress
import json
import os
import re
import socket
from collections.abc import AsyncIterator
from typing import Any
from urllib.parse import urlparse

import httpx

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_LOCAL_LLM_PORTS = {11434, 8000, 8080, 1234}
BLOCKED_METADATA_HOSTS = {
    "169.254.169.254",
    "169.254.170.2",
    "fd00:ec2::254",
    "metadata.google.internal",
    "metadata.goog",
    "metadata",
}


def _allow_local_llm() -> bool:
    return os.environ.get("CITELENS_ALLOW_LOCAL_LLM", "").strip().lower() in {"1", "true", "yes"}


_PRIVATE_NETWORKS = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("100.64.0.0/10"),
    ipaddress.ip_network("fc00::/7"),
)


def _is_disallowed_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address, *, allow_loopback: bool) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if ip.is_link_local or ip.is_multicast or ip.is_unspecified:
        return True
    if ip.is_loopback:
        return not allow_loopback
    for net in _PRIVATE_NETWORKS:
        if ip.version == net.version and ip in net:
            return True
    return False


def validate_base_url(base_url: str) -> str:
    """Strictly validate an LLM base URL against SSRF, metadata endpoints, and disallowed private IPs."""
    cleaned = base_url.strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc or not parsed.hostname:
        raise ValueError(
            "Invalid base_url: only http:// and https:// URLs with a valid host are allowed."
        )

    host = parsed.hostname.strip().lower().rstrip(".")
    if host in BLOCKED_METADATA_HOSTS:
        raise ValueError("Invalid base_url: cloud metadata endpoints are not allowed.")

    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    is_local_host = host in {"localhost", "127.0.0.1", "::1"}
    allow_loopback = _allow_local_llm() or (is_local_host and port in DEFAULT_LOCAL_LLM_PORTS)

    if is_local_host:
        if not allow_loopback:
            raise ValueError(
                "Invalid base_url: localhost targets require CITELENS_ALLOW_LOCAL_LLM=1 "
                "or a default local LLM port."
            )
        return cleaned

    # Check literal IP addresses first
    try:
        ip_literal = ipaddress.ip_address(host)
    except ValueError:
        ip_literal = None

    if ip_literal is not None:
        if _is_disallowed_ip(ip_literal, allow_loopback=allow_loopback):
            raise ValueError("Invalid base_url: private, loopback, or reserved IP addresses are not allowed.")
        return cleaned

    # Resolve hostname via DNS (fail-closed) and block private/metadata IPs
    try:
        addrinfo = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ValueError("Could not resolve host") from exc

    for _, _, _, _, sockaddr in addrinfo:
        ip_str = sockaddr[0]
        try:
            resolved_ip = ipaddress.ip_address(ip_str)
        except ValueError:
            continue
        if _is_disallowed_ip(resolved_ip, allow_loopback=allow_loopback):
            raise ValueError(
                "Invalid base_url: host resolves to a private, loopback, or reserved IP address."
            )

    return cleaned


def _build_context_block(chunks: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for ch in chunks:
        page = ch["page"]
        cidx = ch["chunk_index"]
        lines.append(f"[p.{page} · #{cidx}]\n{ch['text']}")
    return "\n\n".join(lines)


def _query_terms(query: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", query.lower()) if len(t) >= 2}


def _extract_relevant_sentences(chunk_text: str, q_terms: set[str], max_sentences: int = 2) -> list[str]:
    raw_sents = re.split(
        r"(?<!\bp\.)(?<!\bEq\.)(?<!\bFig\.)(?<!\bvs\.)(?<!\bDr\.)(?<=[.!?])\s+(?=[A-Z0-9])",
        chunk_text.strip(),
    )
    sents = [s.strip() for s in raw_sents if len(s.strip()) >= 20]
    if not sents:
        return [chunk_text.strip()] if chunk_text.strip() else []

    scored: list[tuple[float, int, str]] = []
    for idx, sent in enumerate(sents):
        s_terms = set(re.findall(r"[a-z0-9]+", sent.lower()))
        overlap = len(q_terms & s_terms)
        # Prefer higher query overlap, slightly favoring earlier sentences for coherence
        scored.append((overlap + (0.15 if idx == 0 else 0.0), idx, sent))

    scored.sort(key=lambda item: (-item[0], item[1]))
    chosen = sorted(scored[:max_sentences], key=lambda item: item[1])
    return [s for _, _, s in chosen]


def synthesize_extractive_answer(query: str, retrieved_chunks: list[dict[str, Any]]) -> str:
    """Generate a clean Markdown answer grounded 100% in the retrieved PDF passages."""
    if not retrieved_chunks:
        return "No relevant passages were found in this document for your question."

    q_terms = _query_terms(query)
    top_chunks = retrieved_chunks[: min(4, len(retrieved_chunks))]

    bullet_lines: list[str] = []
    seen_sentences: set[str] = set()

    for ch in top_chunks:
        page = ch["page"]
        cidx = ch["chunk_index"]
        cite = f"[p.{page} · #{cidx}]"
        selected = _extract_relevant_sentences(ch["text"], q_terms, max_sentences=2)
        for sent in selected:
            norm = sent.lower().strip()
            if norm in seen_sentences:
                continue
            seen_sentences.add(norm)
            cleaned = sent.rstrip()
            if not cleaned.endswith((".", "!", "?")):
                cleaned += "."
            bullet_lines.append(f"- {cleaned} {cite}")
            if len(bullet_lines) >= 5:
                break
        if len(bullet_lines) >= 5:
            break

    if not bullet_lines:
        first = top_chunks[0]
        cite = f"[p.{first['page']} · #{first['chunk_index']}]"
        bullet_lines.append(f"- {first['text'].strip()} {cite}")

    return "### Grounded Evidence\n\n" + "\n".join(bullet_lines)


CHAT_SYSTEM_PROMPT = (
    "You are CiteLens, a rigorous research assistant. Answer the user's question using ONLY "
    "the provided PDF source passages. Every substantive sentence MUST end with an inline "
    "citation matching the exact passage label, e.g. [p.2 · #5]. Do not invent facts or invert "
    "empirical results. If the passages do not answer the question, state so clearly."
)


def resolve_llm_config(
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
) -> tuple[bool, str, str, str]:
    """Resolve (use_remote, endpoint_base, api_key, model) with SSRF and credential-isolation guards."""
    env_base = (os.environ.get("OPENAI_BASE_URL") or "").strip().rstrip("/")
    caller_base = (base_url or "").strip().rstrip("/")
    caller_key = (api_key or "").strip()
    env_key = (os.environ.get("OPENAI_API_KEY") or "").strip()

    if caller_base and caller_base != env_base:
        # Caller supplied a custom base_url: never leak server-side OPENAI_API_KEY.
        resolved_key = caller_key
    else:
        resolved_key = caller_key or env_key

    resolved_base = caller_base or env_base
    resolved_model = (model or os.environ.get("OPENAI_MODEL") or DEFAULT_OPENAI_MODEL).strip()

    if resolved_base:
        resolved_base = validate_base_url(resolved_base)

    use_remote = bool(resolved_key or resolved_base)
    endpoint_base = resolved_base or DEFAULT_OPENAI_BASE_URL
    return use_remote, endpoint_base, resolved_key, resolved_model


async def stream_chat_answer(
    query: str,
    retrieved_chunks: list[dict[str, Any]],
    *,
    history: list[dict[str, str]] | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
) -> tuple[str, AsyncIterator[str]]:
    """Return (mode, async_token_iterator) using OpenAI-compatible streaming or extractive fallback."""
    use_remote, endpoint_base, resolved_key, resolved_model = await asyncio.to_thread(
        resolve_llm_config,
        api_key=api_key,
        base_url=base_url,
        model=model,
    )

    if not use_remote:
        answer = synthesize_extractive_answer(query, retrieved_chunks)

        async def _extractive_stream() -> AsyncIterator[str]:
            # Stream in natural token-sized pieces preserving newlines and spacing
            pieces = re.findall(r"\S+\s*|\n+", answer)
            for piece in pieces:
                yield piece
                await asyncio.sleep(0)

        return "extractive", _extractive_stream()

    url = f"{endpoint_base}/chat/completions"

    system_prompt = CHAT_SYSTEM_PROMPT
    context_block = _build_context_block(retrieved_chunks)
    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    if history:
        for turn in history[-6:]:
            role = turn.get("role", "")
            content = turn.get("content", "")
            if role in {"user", "assistant"} and content:
                messages.append({"role": role, "content": content})
    messages.append(
        {
            "role": "user",
            "content": f"Source Passages:\n\n{context_block}\n\nQuestion: {query}",
        }
    )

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
            timeout=httpx.Timeout(60.0, connect=10.0),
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


# ---------------------------------------------------------------------------
# Studio Generator (Summary, Flashcards, Outline) with Exact Spatial Anchors
# ---------------------------------------------------------------------------


def _first_sentence(text: str, max_chars: int = 240) -> str:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    sent = parts[0].strip() if parts else text.strip()
    if len(sent) > max_chars:
        sent = sent[: max_chars - 1].rsplit(" ", 1)[0] + "…"
    return sent


def _looks_like_heading(text: str) -> str | None:
    # Detect numbered section headers like "1. Introduction" or "2. Paged Attention..."
    m = re.match(r"^(\d+(?:\.\d+)?\.?\s+[A-Z][^\n.!?]{3,75})(?:\s+|$)", text.strip())
    if m:
        return m.group(1).strip()
    if text.strip().startswith("Abstract"):
        return "Abstract"
    if text.strip().startswith("References"):
        return "References"
    return None


def _pick_representative_chunks(chunks: list[dict[str, Any]], max_items: int) -> list[dict[str, Any]]:
    if len(chunks) <= max_items:
        return chunks
    # Spread selections evenly across pages so every page is represented
    step = len(chunks) / max_items
    selected: list[dict[str, Any]] = []
    used: set[int] = set()
    for i in range(max_items):
        idx = min(len(chunks) - 1, int(round(i * step)))
        if idx not in used:
            used.add(idx)
            selected.append(chunks[idx])
    return selected


def generate_studio(
    chunks: list[dict[str, Any]],
    mode: str,
    doc_title: str = "",
) -> dict[str, Any]:
    """Generate spatially anchored Study Studio outputs: summary, flashcards, or outline."""
    norm_mode = mode.strip().lower()
    if norm_mode not in {"summary", "flashcards", "outline"}:
        raise ValueError("Unsupported studio mode. Expected one of: summary, flashcards, outline.")

    if not chunks:
        return {"mode": norm_mode, "title": doc_title or "Document Studio", "items": []}

    if norm_mode == "summary":
        chosen = _pick_representative_chunks(chunks, max_items=6)
        items = []
        for idx, ch in enumerate(chosen, start=1):
            heading = _looks_like_heading(ch["text"]) or f"Key Takeaway {idx} (p.{ch['page']})"
            items.append(
                {
                    "heading": heading,
                    "text": _first_sentence(ch["text"], max_chars=280),
                    "page": ch["page"],
                    "chunk_id": ch["id"],
                    "chunk_index": ch["chunk_index"],
                    "bbox": ch["bbox"],
                }
            )
        return {
            "mode": "summary",
            "title": f"Executive Summary — {doc_title}" if doc_title else "Executive Summary",
            "items": items,
        }

    if norm_mode == "flashcards":
        # Prefer substantive chunks (longer than 90 chars) for study flashcards
        substantive = [c for c in chunks if len(c["text"]) >= 90] or chunks
        chosen = _pick_representative_chunks(substantive, max_items=6)
        items = []
        for idx, ch in enumerate(chosen, start=1):
            text = ch["text"].strip()
            heading = _looks_like_heading(text)
            if heading:
                question = f"What are the key findings or concepts in '{heading}'?"
            else:
                # Extract a crisp topic phrase from the opening words
                topic_words = " ".join(text.split()[:8]).rstrip(".,;:")
                question = f"Explain the significance of: \"{topic_words}…\" (Page {ch['page']})"
            items.append(
                {
                    "question": question,
                    "answer": _first_sentence(text, max_chars=300),
                    "page": ch["page"],
                    "chunk_id": ch["id"],
                    "chunk_index": ch["chunk_index"],
                    "bbox": ch["bbox"],
                }
            )
        return {
            "mode": "flashcards",
            "title": f"Study Flashcards — {doc_title}" if doc_title else "Study Flashcards",
            "items": items,
        }

    # norm_mode == "outline"
    outline_items: list[dict[str, Any]] = []
    for ch in chunks:
        heading = _looks_like_heading(ch["text"])
        if heading:
            outline_items.append(
                {
                    "section": heading,
                    "summary": _first_sentence(ch["text"], max_chars=220),
                    "page": ch["page"],
                    "chunk_id": ch["id"],
                    "chunk_index": ch["chunk_index"],
                    "bbox": ch["bbox"],
                }
            )

    # Fallback if the PDF has no numbered section headings: group by first chunk of each page
    if not outline_items:
        seen_pages: set[int] = set()
        for ch in chunks:
            if ch["page"] not in seen_pages:
                seen_pages.add(ch["page"])
                outline_items.append(
                    {
                        "section": f"Page {ch['page']} Overview",
                        "summary": _first_sentence(ch["text"], max_chars=220),
                        "page": ch["page"],
                        "chunk_id": ch["id"],
                        "chunk_index": ch["chunk_index"],
                        "bbox": ch["bbox"],
                    }
                )

    return {
        "mode": "outline",
        "title": f"Document Outline — {doc_title}" if doc_title else "Document Outline",
        "items": outline_items,
    }
