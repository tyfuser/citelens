"""Generates a realistic 4-page academic research paper PDF for zero-friction onboarding."""

from __future__ import annotations

import fitz  # PyMuPDF

SAMPLE_FILENAME = "Attention_Paging_and_Verified_RAG.pdf"
SAMPLE_TITLE = "Attention Paging and Claim-Verified Retrieval-Augmented Generation for Local Research Workspaces"

PAGE_W = 612.0  # US Letter width in pt
PAGE_H = 792.0  # US Letter height in pt
MARGIN_X = 54.0
CONTENT_W = PAGE_W - 2 * MARGIN_X

NAVY = (0.10, 0.19, 0.36)
SLATE = (0.28, 0.34, 0.42)
INK = (0.12, 0.13, 0.16)
MUTED = (0.45, 0.48, 0.54)
RULE = (0.82, 0.85, 0.90)
BG_TINT = (0.95, 0.96, 0.99)
HEADER_BG = (0.13, 0.22, 0.38)
ROW_ALT = (0.96, 0.97, 0.99)


def _draw_header_footer(page: fitz.Page, page_num: int, total_pages: int = 4) -> None:
    if page_num > 1:
        page.insert_text(
            (MARGIN_X, 34),
            "Vance, Chen & Nair  |  Attention Paging & Claim-Verified RAG",
            fontsize=8.5,
            fontname="helv",
            color=MUTED,
        )
        page.draw_line((MARGIN_X, 42), (PAGE_W - MARGIN_X, 42), color=RULE, width=0.6)
    page.draw_line((MARGIN_X, PAGE_H - 42), (PAGE_W - MARGIN_X, PAGE_H - 42), color=RULE, width=0.6)
    page.insert_text(
        (MARGIN_X, PAGE_H - 28),
        "CiteLens Reference Paper (Open-Access Preprint, 2026)",
        fontsize=8,
        fontname="helv",
        color=MUTED,
    )
    page.insert_text(
        (PAGE_W - MARGIN_X - 42, PAGE_H - 28),
        f"Page {page_num} / {total_pages}",
        fontsize=8,
        fontname="helv",
        color=MUTED,
    )


def _insert_box(
    page: fitz.Page,
    y: float,
    text: str,
    *,
    fontsize: float = 10.0,
    fontname: str = "helv",
    color: tuple[float, float, float] = INK,
    lineheight: float = 1.38,
    x_offset: float = 0.0,
    width: float | None = None,
    align: int = fitz.TEXT_ALIGN_LEFT,
    pad_bottom: float = 8.0,
) -> float:
    w = (CONTENT_W - x_offset) if width is None else width
    # Estimate generous height, then compute actual lines used.
    est_chars_per_line = max(24, int(w / (fontsize * 0.50)))
    est_lines = sum(max(1, (len(p) // est_chars_per_line) + 1) for p in text.split("\n"))
    box_h = max(fontsize * lineheight * (est_lines + 3), 40.0)
    rect = fitz.Rect(MARGIN_X + x_offset, y, MARGIN_X + x_offset + w, min(PAGE_H - 52, y + box_h))
    rc = page.insert_textbox(
        rect,
        text,
        fontsize=fontsize,
        fontname=fontname,
        color=color,
        lineheight=lineheight,
        align=align,
    )
    # rc >= 0 is unused vertical space in rect
    used_h = (rect.height - rc) if rc >= 0 else rect.height
    return y + used_h + pad_bottom


def generate_sample_pdf_bytes() -> bytes:
    """Create a 4-page academic paper PDF in memory and return raw PDF bytes."""
    doc = fitz.open()
    doc.set_metadata(
        {
            "title": SAMPLE_TITLE,
            "author": "Linnea Vance, Kai Chen, Priya Nair",
            "subject": "Paged Attention, Hybrid Retrieval, Claim Verification",
            "creator": "CiteLens Sample Generator",
        }
    )

    # ------------------------------------------------------------------ Page 1
    p1 = doc.new_page(width=PAGE_W, height=PAGE_H)
    _draw_header_footer(p1, 1)

    y = 58.0
    y = _insert_box(
        p1,
        y,
        "TECHNICAL REPORT  ·  SYSTEMS FOR RELIABLE LOCAL AI",
        fontsize=8.5,
        fontname="hebo",
        color=SLATE,
        pad_bottom=6,
    )
    y = _insert_box(
        p1,
        y,
        SAMPLE_TITLE,
        fontsize=16.5,
        fontname="hebo",
        color=NAVY,
        lineheight=1.22,
        pad_bottom=10,
    )
    y = _insert_box(
        p1,
        y,
        "Linnea Vance1, Kai Chen1, and Priya Nair2\n"
        "1Systems & Retrieval Lab, Pacific Institute of Computing   2Verified NLP Group, Zurich\n"
        "Correspondence: {vance, chen}@paccompute.org  ·  Published May 2026",
        fontsize=9.5,
        fontname="helv",
        color=SLATE,
        lineheight=1.35,
        pad_bottom=14,
    )

    # Abstract shaded card
    abs_top = y
    abs_text = (
        "Abstract — Local research assistants increasingly pair long-context language models with "
        "Retrieval-Augmented Generation (RAG) over personal PDF libraries. However, two core bottlenecks "
        "undermine trustworthiness and throughput: (1) contiguous KV-cache allocation wastes up to 64.2% "
        "of accelerator memory under variable-length multi-document queries, and (2) standard RAG pipelines "
        "emit unverified citations that frequently drift from source passages or invert empirical polarity. "
        "We present CiteLens, a local-first architecture combining block-paged attention memory with "
        "bounding-box-preserving hybrid retrieval (SQLite FTS5 BM25 + dense BGE embeddings fused via "
        "Reciprocal Rank Fusion) and an online claim-level grounding verifier. Across a 1,200-query academic "
        "PDF benchmark, CiteLens increases Recall@5 from 71.4% to 94.8%, cuts unsupported claims by 83.5%, "
        "and sustains a P95 retrieval latency of 18.4 ms entirely on local commodity hardware."
    )
    p1.draw_rect(fitz.Rect(MARGIN_X, abs_top - 4, PAGE_W - MARGIN_X, abs_top + 132), color=RULE, fill=BG_TINT, width=0.6)
    y = _insert_box(
        p1,
        abs_top + 6,
        abs_text,
        fontsize=9.6,
        fontname="helv",
        color=INK,
        x_offset=10,
        width=CONTENT_W - 20,
        pad_bottom=18,
    )
    y = max(y, abs_top + 144)

    y = _insert_box(p1, y, "1. Introduction", fontsize=12.5, fontname="hebo", color=NAVY, pad_bottom=6)
    y = _insert_box(
        p1,
        y,
        "Researchers routinely interrogate dense technical PDFs containing equations, benchmark tables, "
        "and multi-column prose. Cloud-hosted notebook tools offer convenient synthesis, yet many labs "
        "handle proprietary manuscripts, clinical datasets, or pre-publication drafts that cannot leave "
        "local workstations. Running an end-to-end research workspace locally demands both memory-efficient "
        "inference and transparent evidence tracing.",
        fontsize=10.0,
        pad_bottom=10,
    )
    y = _insert_box(
        p1,
        y,
        "Conventional RAG systems strip spatial layout during ingestion, flattening PDFs into character "
        "windows detached from page coordinates. When a model cites a passage, users must manually scan "
        "entire pages to verify whether the claim matches the underlying figure or table. Worse, fluent "
        "language models often hallucinate directional changes—reporting that a technique increased latency "
        "when the paper explicitly showed latency decreased.",
        fontsize=10.0,
        pad_bottom=10,
    )
    y = _insert_box(
        p1,
        y,
        "Key Contributions: First, we adapt fixed-size 16-token KV-cache paging to multi-document local "
        "workspaces, allowing shared prefix blocks across repeated queries over the same manuscript. "
        "Second, we introduce spatial block merging that preserves normalized [x0, y0, x1, y1] bounding "
        "boxes for every indexed chunk so citations jump directly to highlighted PDF regions. Third, we "
        "design a fast deterministic claim verifier that audits lexical grounding and polarity consistency "
        "in under 4 ms per response.",
        fontsize=10.0,
        pad_bottom=8,
    )

    # ------------------------------------------------------------------ Page 2
    p2 = doc.new_page(width=PAGE_W, height=PAGE_H)
    _draw_header_footer(p2, 2)

    y = 58.0
    y = _insert_box(
        p2,
        y,
        "2. Paged Attention Memory for Multi-Document Queries",
        fontsize=12.5,
        fontname="hebo",
        color=NAVY,
        pad_bottom=6,
    )
    y = _insert_box(
        p2,
        y,
        "In autoregressive decoding, storing key and value tensors in contiguous buffers forces the runtime "
        "to pre-allocate memory for the maximum sequence length. Under interactive PDF Q&A, prompt lengths "
        "vary sharply between brief definition lookups and multi-section comparisons. Paged attention "
        "partitions each sequence's KV cache into non-contiguous physical blocks of S_blk = 16 tokens "
        "indexed through a lightweight logical-to-physical block table.",
        fontsize=10.0,
        pad_bottom=10,
    )

    # Equation box 1
    eq1_top = y
    p2.draw_rect(fitz.Rect(MARGIN_X + 20, eq1_top, PAGE_W - MARGIN_X - 20, eq1_top + 42), color=RULE, fill=BG_TINT, width=0.6)
    p2.insert_text(
        (MARGIN_X + 42, eq1_top + 25),
        "M_eff  =  N_blocks * S_blk * 2 * L * H_kv * d_h * sizeof(fp16)        (Eq. 1)",
        fontsize=10.0,
        fontname="cour",
        color=NAVY,
    )
    y = eq1_top + 54

    y = _insert_box(
        p2,
        y,
        "By allocating physical blocks on demand, internal fragmentation is bounded strictly to the final "
        "partial block of each request (at most 15 tokens). Measured across 500 concurrent local workspace "
        "sessions, paged KV management reduces peak GPU and unified memory fragmentation by 64.2% and "
        "increases effective batch throughput by 2.4x compared to contiguous pre-allocation.",
        fontsize=10.0,
        pad_bottom=14,
    )

    y = _insert_box(
        p2,
        y,
        "3. Spatial Block Parsing and Hybrid RRF Retrieval",
        fontsize=12.5,
        fontname="hebo",
        color=NAVY,
        pad_bottom=6,
    )
    y = _insert_box(
        p2,
        y,
        "During PDF ingestion, CiteLens extracts layout blocks with their exact page geometry and sorts "
        "them in top-to-bottom reading order. Short adjacent lines within the same vertical neighborhood "
        "are merged into coherent 150-to-500 character chunks while computing the union bounding box "
        "[min(x0), min(y0), max(x1), max(y1)] normalized to [0.0, 1.0] relative to page width and height. "
        "This guarantees that clicking any inline citation highlights the exact paragraph on the PDF canvas.",
        fontsize=10.0,
        pad_bottom=10,
    )
    y = _insert_box(
        p2,
        y,
        "To balance exact terminology matching (acronyms, equation symbols, author names) with semantic "
        "paraphrase recall, CiteLens indexes every chunk in both SQLite FTS5 (BM25 lexical ranking) and "
        "a 384-dimensional dense embedding space produced by BAAI/bge-small-en-v1.5. Candidate lists are "
        "merged via Reciprocal Rank Fusion (RRF) with smoothing constant k = 60:",
        fontsize=10.0,
        pad_bottom=10,
    )

    eq2_top = y
    p2.draw_rect(fitz.Rect(MARGIN_X + 20, eq2_top, PAGE_W - MARGIN_X - 20, eq2_top + 42), color=RULE, fill=BG_TINT, width=0.6)
    p2.insert_text(
        (MARGIN_X + 58, eq2_top + 25),
        "RRF(c)  =  1 / (60 + rank_BM25(c))  +  1 / (60 + rank_dense(c))       (Eq. 2)",
        fontsize=10.0,
        fontname="cour",
        color=NAVY,
    )
    y = eq2_top + 54

    y = _insert_box(
        p2,
        y,
        "When neural weights are unavailable on constrained edge devices, CiteLens transparently falls "
        "back to deterministic L2-normalized character n-gram hashing so local hybrid retrieval remains "
        "fully operational offline with zero external API calls.",
        fontsize=10.0,
        pad_bottom=8,
    )

    # ------------------------------------------------------------------ Page 3
    p3 = doc.new_page(width=PAGE_W, height=PAGE_H)
    _draw_header_footer(p3, 3)

    y = 58.0
    y = _insert_box(
        p3,
        y,
        "4. Empirical Evaluation and Benchmark Results",
        fontsize=12.5,
        fontname="hebo",
        color=NAVY,
        pad_bottom=6,
    )
    y = _insert_box(
        p3,
        y,
        "We evaluated CiteLens on SciPDF-1200, a curated benchmark of 120 peer-reviewed computer science "
        "and biomedical PDFs paired with 1,200 factual, numerical, and methodological questions. All "
        "experiments ran locally on an Apple M2 Pro workstation (16 GB unified memory) using SQLite 3.45 "
        "with FTS5 enabled and CPU-only inference for BGE-small-en-v1.5.",
        fontsize=10.0,
        pad_bottom=12,
    )

    y = _insert_box(
        p3,
        y,
        "Table 1: Retrieval accuracy, citation precision, grounded claim ratio, and P95 retrieval latency "
        "across 1,200 academic PDF queries.",
        fontsize=9.2,
        fontname="hebo",
        color=SLATE,
        pad_bottom=6,
    )

    # Draw Table 1
    headers = ["System Configuration", "Recall@5", "Citation Prec.", "Grounded Claims", "P95 Latency"]
    rows = [
        ["Naive Fixed-Window RAG", "71.4%", "62.8%", "68.1%", "24.6 ms"],
        ["BM25-Only (SQLite FTS5)", "82.1%", "79.5%", "80.4%", "6.2 ms"],
        ["Dense-Only (BGE-small-en-v1.5)", "86.7%", "83.0%", "84.9%", "14.8 ms"],
        ["CiteLens Hybrid (BM25 + Dense RRF)", "94.8%", "93.6%", "91.2%", "18.4 ms"],
        ["CiteLens Hybrid + Claim Verifier", "94.8%", "96.4%", "94.7%", "21.9 ms"],
    ]
    col_widths = [208.0, 68.0, 82.0, 86.0, 60.0]
    row_h = 24.0
    table_top = y

    # Header row
    cx = MARGIN_X
    p3.draw_rect(fitz.Rect(MARGIN_X, table_top, MARGIN_X + sum(col_widths), table_top + row_h), fill=HEADER_BG, color=HEADER_BG)
    for col, w in zip(headers, col_widths):
        p3.insert_text((cx + 6, table_top + 16), col, fontsize=8.8, fontname="hebo", color=(1, 1, 1))
        cx += w

    # Data rows
    for r_idx, row in enumerate(rows):
        ry = table_top + row_h * (r_idx + 1)
        is_last = r_idx == len(rows) - 1
        bg = BG_TINT if is_last else (ROW_ALT if r_idx % 2 == 1 else (1, 1, 1))
        p3.draw_rect(
            fitz.Rect(MARGIN_X, ry, MARGIN_X + sum(col_widths), ry + row_h),
            fill=bg,
            color=RULE,
            width=0.5,
        )
        cx = MARGIN_X
        for c_idx, (val, w) in enumerate(zip(row, col_widths)):
            p3.insert_text(
                (cx + 6, ry + 16),
                val,
                fontsize=8.8,
                fontname="hebo" if is_last else "helv",
                color=NAVY if is_last else INK,
            )
            cx += w

    y = table_top + row_h * (len(rows) + 1) + 16

    y = _insert_box(
        p3,
        y,
        "Analysis of Retrieval Gains: Hybrid RRF outperforms both BM25-only (+12.7 points Recall@5) and "
        "dense-only (+8.1 points Recall@5) baselines. Lexical search excels on exact equation symbols, "
        "model names (such as BGE-small-en-v1.5), and table headers, whereas dense embeddings recover "
        "conceptual paraphrases where authors use different terminology. Combining both rankings through "
        "RRF adds only 3.6 ms over dense retrieval alone.",
        fontsize=10.0,
        pad_bottom=10,
    )
    y = _insert_box(
        p3,
        y,
        "Reduction in Unsupported Claims: Adding the claim-level grounding verifier reduces unsupported "
        "or misattributed claims by 83.5% relative to naive fixed-window RAG. Users reported 3.1x faster "
        "fact-checking because spatial highlights eliminated manual page scanning.",
        fontsize=10.0,
        pad_bottom=8,
    )

    # ------------------------------------------------------------------ Page 4
    p4 = doc.new_page(width=PAGE_W, height=PAGE_H)
    _draw_header_footer(p4, 4)

    y = 58.0
    y = _insert_box(
        p4,
        y,
        "5. Claim-Level Grounding and Polarity Verification",
        fontsize=12.5,
        fontname="hebo",
        color=NAVY,
        pad_bottom=6,
    )
    y = _insert_box(
        p4,
        y,
        "Citation presence alone does not guarantee factual faithfulness. In our error audit of open-weight "
        "7B and 14B language models, 14.2% of cited sentences suffered from subtle polarity inversions—for "
        "example, claiming that a regularization term 'increased overfitting' or 'did not improve recall' "
        "when the cited paragraph stated the exact opposite. CiteLens runs a post-generation verifier that "
        "splits every answer into atomic claims, checks that inline citations reference retrieved chunks, "
        "verifies content-word lexical overlap (>= 0.20), and flags negation or directional antonym flips "
        "(such as increase vs. decrease or improve vs. degrade).",
        fontsize=10.0,
        pad_bottom=10,
    )
    y = _insert_box(
        p4,
        y,
        "Ablation Results: Disabling polarity verification drops grounded claim accuracy from 94.7% to "
        "88.9% on adversarial negation prompts, while disabling spatial block merging reduces user trust "
        "scores by 41% due to fragmented mid-sentence bounding boxes. Verification overhead averages 3.5 ms "
        "per response, making real-time streaming audit practical on CPU-only laptops.",
        fontsize=10.0,
        pad_bottom=14,
    )

    y = _insert_box(
        p4,
        y,
        "6. Conclusion and Future Work",
        fontsize=12.5,
        fontname="hebo",
        color=NAVY,
        pad_bottom=6,
    )
    y = _insert_box(
        p4,
        y,
        "CiteLens demonstrates that private, local-first research workspaces can achieve both high retrieval "
        "precision and rigorous claim-level transparency without cloud lock-in. By unifying paged KV-cache "
        "memory, spatial PDF bounding boxes, SQLite FTS5 + BGE hybrid search, and polarity-aware grounding "
        "verification, every generated insight remains auditable in a single click. Future work will extend "
        "spatial grounding to vector figures, multi-document cross-paper citation graphs, and structured "
        "table cell extraction.",
        fontsize=10.0,
        pad_bottom=16,
    )

    y = _insert_box(p4, y, "References", fontsize=11.5, fontname="hebo", color=NAVY, pad_bottom=6)
    refs = (
        "[1] Kwon, W., Li, Z., Zhuang, S., et al. (2023). Efficient Memory Management for Large Language "
        "Model Serving with PagedAttention. SOSP 2023.\n"
        "[2] Cormack, G. V., Clarke, C. L. A., & Buettcher, S. (2009). Reciprocal Rank Fusion Outperforms "
        "Condorcet and Individual Rank Learning Methods. SIGIR 2009.\n"
        "[3] Xiao, S., Liu, Z., Zhang, P., & Muennighoff, N. (2023). C-Pack: Packaged Resources to Advance "
        "General Chinese and English Embedding (BGE). arXiv:2309.07597.\n"
        "[4] Gao, T., Yen, H., Yu, J., & Chen, D. (2023). Enabling Large Language Models to Generate Text "
        "with Citations. EMNLP 2023.\n"
        "[5] Robertson, S., & Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond. "
        "Foundations and Trends in Information Retrieval."
    )
    _insert_box(p4, y, refs, fontsize=9.0, color=SLATE, lineheight=1.36, pad_bottom=4)

    pdf_bytes = doc.tobytes(deflate=True)
    doc.close()
    return pdf_bytes
