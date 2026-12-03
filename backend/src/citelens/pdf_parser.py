"""PDF ingestion and spatial bounding-box chunking powered by PyMuPDF (fitz)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import fitz  # PyMuPDF

MAX_PDF_BYTES = 25 * 1024 * 1024  # 25 MB
MAX_PAGES = 200
MAX_CHUNKS = 2000
MIN_CHUNK_CHARS = 150
TARGET_CHUNK_CHARS = 480
MAX_CHUNK_CHARS = 650
MAX_VERTICAL_GAP = 0.12  # Normalized page height threshold for merging adjacent blocks


class PDFValidationError(ValueError):
    """Raised when an uploaded file is not a valid PDF or exceeds size limits."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass
class ParsedChunk:
    chunk_index: int  # 1-indexed within the document
    page: int  # 1-indexed page number
    bbox: list[float]  # [x0, y0, x1, y1] normalized to 0.0..1.0
    text: str


@dataclass
class ParsedDocument:
    title: str
    page_count: int
    chunks: list[ParsedChunk]


def validate_pdf_bytes(data: bytes, filename: str = "") -> None:
    """Validate PDF magic header and file size constraints."""
    if not data:
        raise PDFValidationError("Uploaded file is empty.", status_code=400)
    if len(data) > MAX_PDF_BYTES:
        raise PDFValidationError(
            f"PDF exceeds maximum allowed size of {MAX_PDF_BYTES // (1024 * 1024)} MB.",
            status_code=413,
        )
    if not data.startswith(b"%PDF-"):
        raise PDFValidationError(
            "Invalid file format: expected a valid PDF document (%PDF- header missing).",
            status_code=400,
        )


def _clean_text(raw: str) -> str:
    # Fix hyphenated line breaks and normalize internal whitespace
    text = re.sub(r"-\s*\n\s*", "", raw)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _clamp01(v: float) -> float:
    return round(max(0.0, min(1.0, v)), 4)


def _union_bbox(a: list[float], b: list[float]) -> list[float]:
    return [
        round(min(a[0], b[0]), 4),
        round(min(a[1], b[1]), 4),
        round(max(a[2], b[2]), 4),
        round(max(a[3], b[3]), 4),
    ]


def _split_long_text(text: str, max_len: int = MAX_CHUNK_CHARS) -> list[str]:
    if len(text) <= max_len:
        return [text]
    sentences = re.split(r"(?<=[.!?])\s+", text)
    parts: list[str] = []
    buf = ""
    for sent in sentences:
        if not buf:
            buf = sent
        elif len(buf) + 1 + len(sent) <= max_len:
            buf = f"{buf} {sent}"
        else:
            parts.append(buf)
            buf = sent
    if buf:
        parts.append(buf)
    # Hard split any single giant sentence without punctuation
    final_parts: list[str] = []
    for part in parts:
        if len(part) <= max_len:
            final_parts.append(part)
        else:
            for i in range(0, len(part), max_len):
                segment = part[i : i + max_len].strip()
                if segment:
                    final_parts.append(segment)
    return final_parts


def _sort_blocks_reading_order(
    text_blocks: list[tuple[list[float], str]],
) -> list[tuple[list[float], str]]:
    """Sort blocks in reading order, preserving left-then-right order on 2-column pages."""
    if not text_blocks:
        return text_blocks

    left_blocks = [b for b in text_blocks if b[0][2] <= 0.52]
    right_blocks = [b for b in text_blocks if b[0][0] >= 0.48]
    spanning_blocks = [b for b in text_blocks if not (b[0][2] <= 0.52 or b[0][0] >= 0.48)]

    if len(left_blocks) >= 2 and len(right_blocks) >= 2:
        col_top_y = min(b[0][1] for b in left_blocks + right_blocks)
        top_span = sorted(
            [b for b in spanning_blocks if b[0][1] < col_top_y],
            key=lambda item: (round(item[0][1], 2), round(item[0][0], 2)),
        )
        bottom_span = sorted(
            [b for b in spanning_blocks if b[0][1] >= col_top_y],
            key=lambda item: (round(item[0][1], 2), round(item[0][0], 2)),
        )
        left_sorted = sorted(left_blocks, key=lambda item: (round(item[0][1], 2), round(item[0][0], 2)))
        right_sorted = sorted(right_blocks, key=lambda item: (round(item[0][1], 2), round(item[0][0], 2)))
        return top_span + left_sorted + right_sorted + bottom_span

    return sorted(text_blocks, key=lambda item: (round(item[0][1], 2), round(item[0][0], 2)))


def _horizontal_overlap_sufficient(a: list[float], b: list[float], min_ratio: float = 0.4) -> bool:
    w1 = a[2] - a[0]
    w2 = b[2] - b[0]
    min_w = min(w1, w2)
    if min_w <= 0.0:
        return False
    x_overlap = min(a[2], b[2]) - max(a[0], b[0])
    return x_overlap >= min_ratio * min_w


def parse_pdf_bytes(data: bytes, filename: str = "document.pdf") -> ParsedDocument:
    """Parse raw PDF bytes into spatially grounded chunks with normalized bboxes."""
    validate_pdf_bytes(data, filename)

    try:
        doc = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise PDFValidationError(f"Unable to parse PDF file: {exc}", status_code=400) from exc

    try:
        page_count = doc.page_count
        if page_count == 0:
            raise PDFValidationError("PDF contains zero pages.", status_code=400)
        if page_count > MAX_PAGES:
            raise PDFValidationError(
                f"PDF exceeds maximum allowed page count of {MAX_PAGES} pages.",
                status_code=400,
            )

        meta_title = ((doc.metadata or {}).get("title") or "").strip()
        chunks: list[ParsedChunk] = []
        chunk_counter = 0
        first_meaningful_line = ""

        for page_idx in range(page_count):
            if chunk_counter >= MAX_CHUNKS:
                break
            page = doc[page_idx]
            page_num = page_idx + 1
            pw = float(page.rect.width) or 1.0
            ph = float(page.rect.height) or 1.0

            raw_blocks = page.get_text("blocks")
            # Filter to text blocks (type == 0) with non-empty text
            text_blocks: list[tuple[list[float], str]] = []
            for blk in raw_blocks:
                if len(blk) < 7 or blk[6] != 0:
                    continue
                cleaned = _clean_text(str(blk[4]))
                if not cleaned:
                    continue
                x0, y0, x1, y1 = float(blk[0]), float(blk[1]), float(blk[2]), float(blk[3])
                bbox = [_clamp01(x0 / pw), _clamp01(y0 / ph), _clamp01(x1 / pw), _clamp01(y1 / ph)]
                # Skip tiny running footer/page-number blocks if very short and at extreme edge
                if len(cleaned) <= 14 and (bbox[1] > 0.94 or bbox[3] < 0.05):
                    continue
                text_blocks.append((bbox, cleaned))

            # Sort in reading order (2-column aware)
            text_blocks = _sort_blocks_reading_order(text_blocks)

            if page_num == 1 and not first_meaningful_line:
                for _, txt in text_blocks:
                    if len(txt) >= 8:
                        first_meaningful_line = txt[:140]
                        break

            # Merge short adjacent blocks into coherent ~150-500 char chunks with union bbox
            cur_text = ""
            cur_bbox: list[float] | None = None

            def flush_current() -> None:
                nonlocal cur_text, cur_bbox, chunk_counter
                if not cur_text or cur_bbox is None:
                    return
                for segment in _split_long_text(cur_text, MAX_CHUNK_CHARS):
                    if chunk_counter >= MAX_CHUNKS:
                        break
                    chunk_counter += 1
                    chunks.append(
                        ParsedChunk(
                            chunk_index=chunk_counter,
                            page=page_num,
                            bbox=list(cur_bbox),
                            text=segment,
                        )
                    )
                cur_text = ""
                cur_bbox = None

            for bbox, txt in text_blocks:
                if chunk_counter >= MAX_CHUNKS:
                    break
                if cur_bbox is None:
                    cur_text = txt
                    cur_bbox = list(bbox)
                    continue

                vertical_gap = bbox[1] - cur_bbox[3]
                combined_len = len(cur_text) + 1 + len(txt)
                should_merge = (
                    -0.015 <= vertical_gap <= MAX_VERTICAL_GAP
                    and _horizontal_overlap_sufficient(cur_bbox, bbox)
                    and combined_len <= TARGET_CHUNK_CHARS
                    and (len(cur_text) < MIN_CHUNK_CHARS or len(txt) < MIN_CHUNK_CHARS)
                )
                if should_merge:
                    cur_text = f"{cur_text} {txt}"
                    cur_bbox = _union_bbox(cur_bbox, bbox)
                else:
                    flush_current()
                    cur_text = txt
                    cur_bbox = list(bbox)

            flush_current()

        if not chunks:
            raise PDFValidationError(
                "No extractable text found in PDF (scanned image-only PDFs are not supported without OCR).",
                status_code=400,
            )

        stem_title = Path(filename).stem.replace("_", " ").replace("-", " ").strip() or "Untitled Document"
        title = meta_title or first_meaningful_line or stem_title

        return ParsedDocument(title=title, page_count=page_count, chunks=chunks)
    finally:
        doc.close()


def parse_pdf_file(path: Path) -> ParsedDocument:
    """Read a PDF file from disk and parse it into spatially grounded chunks."""
    return parse_pdf_bytes(path.read_bytes(), filename=path.name)
