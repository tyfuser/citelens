"""Claim-level lexical grounding and polarity/negation verifier."""

from __future__ import annotations

import re
from typing import Any

# Matches [p.2 · #5], [p. 2, #5], [#5], [p.2 · #abc_c5], etc.
# Group 1 = optional page number, Group 2 = chunk index or chunk ID
CITATION_PATTERN = re.compile(
    r"\[(?:p\.?\s*(\d+)\s*[·•,|\-]\s*)?#([A-Za-z0-9_-]+)\]",
    re.IGNORECASE,
)

NUMERIC_PATTERN = re.compile(r"\b\d+(?:\.\d+)?%?")
CLAUSE_SPLIT_PATTERN = re.compile(r"\s*(?:,|;|\band\b|\bwhile\b|\bwhereas\b|\bbut\b|\balthough\b)\s*", re.IGNORECASE)

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by",
    "from", "as", "is", "are", "was", "were", "be", "been", "being", "this", "that", "these",
    "those", "it", "its", "they", "their", "them", "we", "our", "you", "your", "he", "she",
    "has", "have", "had", "do", "does", "did", "will", "would", "can", "could", "may", "might",
    "should", "into", "over", "under", "about", "between", "through", "during", "while", "when",
    "where", "which", "who", "whom", "what", "how", "than", "then", "also", "such", "each",
    "both", "all", "any", "some", "most", "other", "more", "very", "just", "only", "using",
    "used", "uses", "paper", "document", "section", "page", "study", "according", "based",
}

NEGATION_WORDS = {
    "not", "no", "never", "none", "neither", "nor", "cannot", "cant", "doesn", "doesnt",
    "don", "dont", "didn", "didnt", "won", "wont", "isn", "isnt", "aren", "arent", "wasn",
    "wasnt", "weren", "werent", "fails", "failed", "failing", "unable", "absent",
}

POSITIVE_DIRECTION = {
    "increase", "increases", "increased", "increasing", "higher", "improve", "improves",
    "improved", "improving", "gain", "gains", "faster", "boost", "boosts", "boosted",
    "outperform", "outperforms", "outperformed", "rise", "rises", "rose", "grow", "grows",
}

NEGATIVE_DIRECTION = {
    "decrease", "decreases", "decreased", "decreasing", "lower", "degrade", "degrades",
    "degraded", "degrading", "drop", "drops", "dropped", "slower", "reduce", "reduces",
    "reduced", "reducing", "decline", "declines", "declined", "worse", "worsen", "worsens",
    "cut", "cuts", "shrink", "shrinks",
}

OVERLAP_THRESHOLD = 0.20


def _normalize_word(word: str) -> str:
    w = word.lower().strip("'")
    if len(w) > 5 and w.endswith("ing"):
        return w[:-3]
    if len(w) > 4 and w.endswith("ed"):
        return w[:-2]
    if len(w) > 4 and w.endswith("es"):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _content_tokens(text: str) -> set[str]:
    raw_words = re.findall(r"[A-Za-z0-9][A-Za-z0-9._%+-]*", text.lower())
    out: set[str] = set()
    for w in raw_words:
        cleaned = w.strip(".,;:")
        if not cleaned or cleaned in STOPWORDS:
            continue
        if len(cleaned) <= 1 and not cleaned.isdigit():
            continue
        out.add(_normalize_word(cleaned))
    return out


def _raw_words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower().replace("'", "")))


def _split_substantive_sentences(answer: str) -> list[str]:
    """Split markdown answer into substantive claim sentences."""
    lines = answer.splitlines()
    candidates: list[str] = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        # Skip pure markdown headings, horizontal rules, or code fence markers
        if stripped.startswith("#") or stripped.startswith("```") or stripped in {"---", "***"}:
            continue
        # Strip leading markdown bullet / numbering
        stripped = re.sub(r"^(?:[-*•]|\d+[.)])\s+", "", stripped)
        # Strip bold/italic markers
        stripped = stripped.replace("**", "").replace("__", "").strip()
        if len(stripped) < 16:
            continue

        # Split into sentences while keeping trailing citations attached to their sentence
        # and avoiding splits on common abbreviations (p., Eq., Fig., vs., Dr.) or decimals.
        parts = re.split(
            r"(?<!\bp\.)(?<!\bEq\.)(?<!\bFig\.)(?<!\bvs\.)(?<!\bDr\.)(?<=[.!?\]])\s+(?=[A-Z])",
            stripped,
        )
        for part in parts:
            s = part.strip()
            if len(s) >= 16:
                candidates.append(s)

    return candidates


def _resolve_cited_chunks(
    citations: list[tuple[str | None, str]],
    chunks: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], str | None]:
    """Resolve every (page, chunk_ref) citation strictly; return (matched_chunks, error_reason)."""
    by_id: dict[str, dict[str, Any]] = {}
    by_index: dict[str, list[dict[str, Any]]] = {}
    doc_ids: set[str] = set()
    for ch in chunks:
        did = ch.get("doc_id")
        if did:
            doc_ids.add(str(did))
        cid = str(ch.get("id", ""))
        if cid:
            by_id[cid.lower()] = ch
        cidx = ch.get("chunk_index")
        if cidx is not None:
            by_index.setdefault(str(cidx), []).append(ch)

    is_multi_doc = len(doc_ids) > 1

    matched: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for page_str, ref in citations:
        key = ref.strip().lower()
        target = by_id.get(key)
        if target is None:
            idx_key: str | None = None
            if key.isdigit():
                idx_key = key
            elif key.startswith("c") and key[1:].isdigit():
                idx_key = key[1:]
            if idx_key is not None:
                candidates = by_index.get(idx_key, [])
                if candidates:
                    if is_multi_doc or len(candidates) > 1:
                        return (
                            [],
                            "Ambiguous numeric citation in multi-document context; use full chunk ID",
                        )
                    target = candidates[0]
        if target is None:
            return [], f"Cited chunk ID #{ref} not found in retrieved passages"
        if page_str is not None:
            cited_page = int(page_str)
            actual_page = target.get("page")
            if actual_page is not None and cited_page != int(actual_page):
                return [], (
                    f"Cited page p.{cited_page} does not match chunk #{ref} "
                    f"(actual page p.{actual_page})"
                )
        tid = str(target.get("id", target.get("chunk_index")))
        if tid not in seen_ids:
            seen_ids.add(tid)
            matched.append(target)
    return matched, None


def _extract_numeric_tokens(text: str) -> list[str]:
    return NUMERIC_PATTERN.findall(text)


def _find_unverified_numbers(claim_text: str, source_text: str) -> list[str]:
    claim_nums = _extract_numeric_tokens(claim_text)
    if not claim_nums:
        return []
    source_nums = set(_extract_numeric_tokens(source_text))
    missing: list[str] = []
    for num in claim_nums:
        if num in source_nums:
            continue
        # Allow bare number in claim to match percentage in source (e.g. "64.2 percent" vs "64.2%")
        if not num.endswith("%") and f"{num}%" in source_nums:
            continue
        if num not in missing:
            missing.append(num)
    return missing


def _clause_direction(words: set[str]) -> str | None:
    has_pos = bool(words & POSITIVE_DIRECTION)
    has_neg = bool(words & NEGATIVE_DIRECTION)
    if has_pos and not has_neg:
        return "pos"
    if has_neg and not has_pos:
        return "neg"
    return None


def _non_direction_tokens(text: str) -> set[str]:
    dir_norm = {_normalize_word(w) for w in (POSITIVE_DIRECTION | NEGATIVE_DIRECTION)}
    return {t for t in _content_tokens(text) if t not in dir_norm}


def _best_matching_source_sentence(claim_text: str, source_text: str) -> str:
    """Select the sentence in source_text with highest content-word overlap with claim_text."""
    claim_toks = _content_tokens(claim_text)
    if not claim_toks:
        return source_text
    sents = re.split(
        r"(?<!\bp\.)(?<!\bEq\.)(?<!\bFig\.)(?<!\bvs\.)(?<!\bDr\.)(?<=[.!?])\s+(?=[A-Z0-9])",
        source_text.strip(),
    )
    sents = [s.strip() for s in sents if s.strip()]
    if len(sents) <= 1:
        return source_text
    best_sent = source_text
    best_score = -1.0
    for s in sents:
        s_toks = _content_tokens(s)
        if not s_toks:
            continue
        score = len(claim_toks & s_toks) / len(claim_toks)
        if score > best_score:
            best_score = score
            best_sent = s
    return best_sent


def _has_polarity_flip(claim_text: str, source_text: str) -> tuple[bool, str]:
    """Detect negation or directional antonym inversions between a claim and its cited source."""
    target_source = _best_matching_source_sentence(claim_text, source_text)
    claim_words = _raw_words(claim_text)
    source_words = _raw_words(target_source)

    claim_neg = bool(claim_words & NEGATION_WORDS)
    source_neg = bool(source_words & NEGATION_WORDS)
    if claim_neg != source_neg:
        if claim_neg and not source_neg:
            return True, "Negation polarity mismatch: claim negates a statement not negated in cited source"
        if source_neg and not claim_neg:
            return True, "Negation polarity mismatch: claim omits negation present in cited source"

    claim_dir = _clause_direction(claim_words)
    src_dir = _clause_direction(source_words)

    # Pure sentence-level directional flip
    if claim_dir == "pos" and src_dir == "neg":
        return True, "Directional polarity flip: claim asserts increase/improvement while source states decrease/reduction"
    if claim_dir == "neg" and src_dir == "pos":
        return True, "Directional polarity flip: claim asserts decrease/reduction while source states increase/improvement"

    # Clause-level directional flip for trade-off sentences containing both positive & negative directions
    claim_clauses = [c.strip() for c in CLAUSE_SPLIT_PATTERN.split(claim_text) if c.strip()]
    source_clauses = [c.strip() for c in CLAUSE_SPLIT_PATTERN.split(target_source) if c.strip()]
    if len(source_clauses) > 1 or len(claim_clauses) > 1:
        for c_clause in claim_clauses:
            c_dir = _clause_direction(_raw_words(c_clause))
            if c_dir is None:
                continue
            c_toks = _non_direction_tokens(c_clause)
            if not c_toks:
                continue
            best_s_clause = ""
            best_overlap = 0
            for s_clause in source_clauses:
                s_toks = _non_direction_tokens(s_clause)
                overlap = len(c_toks & s_toks)
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_s_clause = s_clause
            if best_overlap >= 1 and best_s_clause:
                s_dir = _clause_direction(_raw_words(best_s_clause))
                if s_dir is not None and s_dir != c_dir:
                    if c_dir == "pos":
                        return (
                            True,
                            "Directional polarity flip: claim asserts increase/improvement while matching source clause states decrease/reduction",
                        )
                    return (
                        True,
                        "Directional polarity flip: claim asserts decrease/reduction while matching source clause states increase/improvement",
                    )

    return False, ""


def verify_answer(answer: str, retrieved_chunks: list[dict[str, Any]]) -> dict[str, Any]:
    """Audit each substantive claim in an answer for citation validity, numbers, lexical overlap, and polarity."""
    sentences = _split_substantive_sentences(answer)
    if not sentences:
        return {
            "verified": False,
            "grounded_ratio": 0.0,
            "claims": [],
        }

    claims_out: list[dict[str, Any]] = []
    grounded_count = 0

    for sent in sentences:
        matches = list(CITATION_PATTERN.finditer(sent))
        parsed_refs: list[tuple[str | None, str]] = [
            (m.group(1), m.group(2)) for m in matches
        ]
        full_tags = [m.group(0) for m in matches]
        clean_claim = CITATION_PATTERN.sub("", sent).strip()

        if not parsed_refs:
            claims_out.append(
                {
                    "text": sent,
                    "citations": [],
                    "grounded": False,
                    "reason": "Missing inline citation",
                }
            )
            continue

        matched_chunks, cite_err = _resolve_cited_chunks(parsed_refs, retrieved_chunks)
        if cite_err or not matched_chunks:
            claims_out.append(
                {
                    "text": sent,
                    "citations": full_tags,
                    "grounded": False,
                    "reason": cite_err or "Cited chunk ID not found in retrieved passages",
                }
            )
            continue

        claim_tokens = _content_tokens(clean_claim)
        combined_source = " ".join(str(ch.get("text", "")) for ch in matched_chunks)
        source_tokens = _content_tokens(combined_source)

        overlap = (len(claim_tokens & source_tokens) / len(claim_tokens)) if claim_tokens else 0.0
        if overlap < OVERLAP_THRESHOLD:
            claims_out.append(
                {
                    "text": sent,
                    "citations": full_tags,
                    "grounded": False,
                    "reason": f"Low lexical overlap with cited passage ({overlap:.2f} < {OVERLAP_THRESHOLD:.2f})",
                }
            )
            continue

        missing_nums = _find_unverified_numbers(clean_claim, combined_source)
        if missing_nums:
            claims_out.append(
                {
                    "text": sent,
                    "citations": full_tags,
                    "grounded": False,
                    "reason": f"Unverified numeric value(s) in claim: {', '.join(missing_nums)}",
                }
            )
            continue

        flipped, flip_reason = _has_polarity_flip(clean_claim, combined_source)
        if flipped:
            claims_out.append(
                {
                    "text": sent,
                    "citations": full_tags,
                    "grounded": False,
                    "reason": flip_reason,
                }
            )
            continue

        grounded_count += 1
        claims_out.append(
            {
                "text": sent,
                "citations": full_tags,
                "grounded": True,
                "reason": f"Verified against cited source (lexical overlap {overlap:.2f})",
            }
        )

    grounded_ratio = round(grounded_count / len(claims_out), 4) if claims_out else 0.0
    verified = len(claims_out) > 0 and grounded_count == len(claims_out)

    return {
        "verified": verified,
        "grounded_ratio": grounded_ratio,
        "claims": claims_out,
    }
