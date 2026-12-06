"""Persistent SQLite + FTS5 store with hybrid BM25 + dense RRF retrieval."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import threading
import unicodedata
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .pdf_parser import ParsedDocument, parse_pdf_bytes
from .sample_pdf import SAMPLE_FILENAME, generate_sample_pdf_bytes

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
RRF_K = 60

FTS_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by",
    "from", "as", "is", "are", "was", "were", "be", "been", "being", "this", "that", "these",
    "those", "it", "its", "they", "their", "them", "we", "our", "you", "your", "he", "she",
    "has", "have", "had", "do", "does", "did", "will", "would", "can", "could", "may", "might",
    "should", "what", "how", "why", "when", "where", "which", "who", "whom", "into", "about",
    "than", "then", "also", "not", "no",
}


# ---------------------------------------------------------------------------
# Embedding Engines (Pure-PyTorch BGE-small-en-v1.5 + Deterministic Fallback)
# ---------------------------------------------------------------------------


class HashedNgramEmbedder:
    """Fast, deterministic offline dense embedder using word + char n-gram hashing."""

    backend_name = "hashed-ngram"

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        norm = re.sub(r"\s+", " ", text.lower()).strip()
        if not norm:
            return vec

        tokens = re.findall(r"[a-z0-9]+", norm)
        # Word unigrams (higher weight) + bigrams
        for tok in tokens:
            h = int.from_bytes(hashlib.blake2b(f"w:{tok}".encode(), digest_size=8).digest(), "little")
            idx = h % self.dim
            sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
            vec[idx] += 2.0 * sign

        for i in range(len(tokens) - 1):
            bg = f"b:{tokens[i]}_{tokens[i + 1]}"
            h = int.from_bytes(hashlib.blake2b(bg.encode(), digest_size=8).digest(), "little")
            idx = h % self.dim
            sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
            vec[idx] += 1.5 * sign

        # Character 3-grams and 4-grams for morphological/paraphrase resilience
        padded = f" {norm} "
        for n in (3, 4):
            for i in range(max(0, len(padded) - n + 1)):
                ng = padded[i : i + n]
                h = int.from_bytes(hashlib.blake2b(f"c{n}:{ng}".encode(), digest_size=8).digest(), "little")
                idx = h % self.dim
                sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
                vec[idx] += 0.5 * sign

        norm_val = math.sqrt(sum(v * v for v in vec))
        if norm_val > 0.0:
            vec = [round(v / norm_val, 6) for v in vec]
        return vec

    def embed_texts(self, texts: list[str], is_query: bool = False) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]


class _WordPieceTokenizer:
    """Minimal BERT WordPiece tokenizer reading vocab.txt directly."""

    def __init__(self, vocab_path: Path) -> None:
        self.vocab: dict[str, int] = {}
        with vocab_path.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                token = line.rstrip("\r\n")
                if token:
                    self.vocab[token] = idx
        self.cls_id = self.vocab.get("[CLS]", 101)
        self.sep_id = self.vocab.get("[SEP]", 102)
        self.unk_id = self.vocab.get("[UNK]", 100)
        self.pad_id = self.vocab.get("[PAD]", 0)

    @staticmethod
    def _strip_accents(text: str) -> str:
        return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")

    def _basic_tokenize(self, text: str) -> list[str]:
        text = self._strip_accents(text.lower())
        out: list[str] = []
        buf: list[str] = []
        for ch in text:
            cat = unicodedata.category(ch)
            if ch.isspace() or cat.startswith("C"):
                if buf:
                    out.append("".join(buf))
                    buf = []
            elif cat.startswith("P") or (33 <= ord(ch) <= 47) or (58 <= ord(ch) <= 64) or (91 <= ord(ch) <= 96) or (123 <= ord(ch) <= 126):
                if buf:
                    out.append("".join(buf))
                    buf = []
                out.append(ch)
            else:
                buf.append(ch)
        if buf:
            out.append("".join(buf))
        return out

    def _wordpiece(self, token: str) -> list[int]:
        if token in self.vocab:
            return [self.vocab[token]]
        if len(token) > 100:
            return [self.unk_id]
        ids: list[int] = []
        start = 0
        while start < len(token):
            end = len(token)
            matched_id: int | None = None
            while start < end:
                sub = token[start:end]
                if start > 0:
                    sub = "##" + sub
                if sub in self.vocab:
                    matched_id = self.vocab[sub]
                    break
                end -= 1
            if matched_id is None:
                return [self.unk_id]
            ids.append(matched_id)
            start = end
        return ids

    def encode_batch(self, texts: list[str], max_length: int = 256) -> tuple[list[list[int]], list[list[int]]]:
        all_ids: list[list[int]] = []
        for text in texts:
            pieces: list[int] = [self.cls_id]
            for tok in self._basic_tokenize(text):
                wp = self._wordpiece(tok)
                if len(pieces) + len(wp) >= max_length:
                    break
                pieces.extend(wp)
            pieces.append(self.sep_id)
            all_ids.append(pieces)
        pad_len = max((len(seq) for seq in all_ids), default=2)
        padded_ids: list[list[int]] = []
        attn_masks: list[list[int]] = []
        for seq in all_ids:
            pad_n = pad_len - len(seq)
            padded_ids.append(seq + [self.pad_id] * pad_n)
            attn_masks.append([1] * len(seq) + [0] * pad_n)
        return padded_ids, attn_masks


class PurePyTorchBGEEmbedder:
    """Zero-transformers pure-PyTorch inference for BAAI/bge-small-en-v1.5."""

    backend_name = "bge-small-en-v1.5"

    def __init__(self, model_dir: Path) -> None:
        import torch
        import torch.nn.functional as F
        from safetensors.torch import load_file

        self._torch = torch
        self._F = F
        self._lock = threading.Lock()

        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        self.hidden_size: int = cfg["hidden_size"]
        self.num_heads: int = cfg["num_attention_heads"]
        self.num_layers: int = cfg["num_hidden_layers"]
        self.head_dim: int = self.hidden_size // self.num_heads
        self.eps: float = cfg.get("layer_norm_eps", 1e-12)
        self.dim = self.hidden_size

        self.tokenizer = _WordPieceTokenizer(model_dir / "vocab.txt")
        self.weights = load_file(str(model_dir / "model.safetensors"), device="cpu")

    def _linear(self, x: Any, prefix: str) -> Any:
        return self._F.linear(x, self.weights[f"{prefix}.weight"], self.weights[f"{prefix}.bias"])

    def _layernorm(self, x: Any, prefix: str) -> Any:
        return self._F.layer_norm(
            x,
            (self.hidden_size,),
            self.weights[f"{prefix}.weight"],
            self.weights[f"{prefix}.bias"],
            self.eps,
        )

    def _forward_batch(self, input_ids: Any, attention_mask: Any) -> Any:
        torch = self._torch
        F = self._F
        bsz, seq_len = input_ids.shape

        word_emb = F.embedding(input_ids, self.weights["embeddings.word_embeddings.weight"])
        pos_ids = torch.arange(seq_len, dtype=torch.long).unsqueeze(0).expand(bsz, seq_len)
        pos_emb = F.embedding(pos_ids, self.weights["embeddings.position_embeddings.weight"])
        tok_type = torch.zeros_like(input_ids)
        type_emb = F.embedding(tok_type, self.weights["embeddings.token_type_embeddings.weight"])

        x = self._layernorm(word_emb + pos_emb + type_emb, "embeddings.LayerNorm")

        # Additive attention mask: (bsz, 1, 1, seq_len)
        ext_mask = (1.0 - attention_mask.float()).unsqueeze(1).unsqueeze(2) * -10000.0

        for i in range(self.num_layers):
            lp = f"encoder.layer.{i}"
            q = self._linear(x, f"{lp}.attention.self.query")
            k = self._linear(x, f"{lp}.attention.self.key")
            v = self._linear(x, f"{lp}.attention.self.value")

            q = q.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            k = k.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            v = v.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

            scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)
            scores = scores + ext_mask
            probs = F.softmax(scores, dim=-1)
            ctx = torch.matmul(probs, v).transpose(1, 2).contiguous().view(bsz, seq_len, self.hidden_size)

            attn_out = self._linear(ctx, f"{lp}.attention.output.dense")
            x = self._layernorm(x + attn_out, f"{lp}.attention.output.LayerNorm")

            inter = F.gelu(self._linear(x, f"{lp}.intermediate.dense"))
            out = self._linear(inter, f"{lp}.output.dense")
            x = self._layernorm(x + out, f"{lp}.output.LayerNorm")

        cls_vec = x[:, 0, :]
        cls_vec = F.normalize(cls_vec, p=2, dim=-1)
        return cls_vec

    def embed_texts(self, texts: list[str], is_query: bool = False) -> list[list[float]]:
        if not texts:
            return []
        torch = self._torch
        prepared = [f"{BGE_QUERY_PREFIX}{t}" if is_query else t for t in texts]
        results: list[list[float]] = []
        batch_size = 16
        with self._lock, torch.no_grad():
            for i in range(0, len(prepared), batch_size):
                batch = prepared[i : i + batch_size]
                ids, masks = self.tokenizer.encode_batch(batch, max_length=256)
                id_t = torch.tensor(ids, dtype=torch.long)
                mask_t = torch.tensor(masks, dtype=torch.long)
                vecs = self._forward_batch(id_t, mask_t).cpu().tolist()
                results.extend([[round(float(v), 6) for v in row] for row in vecs])
        return results


def _candidate_bge_dirs() -> list[Path]:
    candidates: list[Path] = []
    env_dir = os.environ.get("CITELENS_BGE_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir).expanduser())
    candidates.extend(
        [
            Path.home() / ".cache" / "citelens" / "bge-small-en-v1.5",
            Path("../.models/bge-small-en-v1.5"),
            Path(__file__).resolve().parents[4] / ".models" / "bge-small-en-v1.5",
        ]
    )
    return candidates


def create_embedder() -> HashedNgramEmbedder | PurePyTorchBGEEmbedder:
    """Instantiate pure-PyTorch BGE embedder if local model + deps exist, else hashed n-gram fallback."""
    if os.environ.get("CITELENS_DISABLE_NEURAL", "").strip().lower() in {"1", "true", "yes"}:
        return HashedNgramEmbedder()

    for candidate in _candidate_bge_dirs():
        if (
            candidate.is_dir()
            and (candidate / "config.json").is_file()
            and (candidate / "model.safetensors").is_file()
            and (candidate / "vocab.txt").is_file()
        ):
            try:
                return PurePyTorchBGEEmbedder(candidate)
            except Exception:
                continue
    return HashedNgramEmbedder()


def _cosine_sim(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _build_fts_query(query: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9]+", query.lower())
    # Deduplicate preserving order; strip common English stopwords and single-char noise
    unique: list[str] = []
    seen: set[str] = set()
    for t in tokens:
        if t not in seen:
            seen.add(t)
            unique.append(t)
    meaningful = [t for t in unique if len(t) >= 2 and t not in FTS_STOPWORDS] or [
        t for t in unique if len(t) >= 2
    ] or unique
    if not meaningful:
        return ""
    return " OR ".join(f'"{t}"' for t in meaningful[:16])


# ---------------------------------------------------------------------------
# Persistent SQLite + FTS5 Store
# ---------------------------------------------------------------------------


class CiteLensStore:
    """SQLite + FTS5 persistent document, spatial chunk, and hybrid search store."""

    def __init__(
        self,
        data_dir: Path | None = None,
        embedder: HashedNgramEmbedder | PurePyTorchBGEEmbedder | None = None,
    ) -> None:
        if data_dir is None:
            env_data = os.environ.get("CITELENS_DATA_DIR", "").strip()
            if env_data:
                data_dir = Path(env_data)
            else:
                data_dir = Path(__file__).resolve().parents[2] / "data"

        self.data_dir = Path(data_dir)
        self.pdf_dir = self.data_dir / "pdfs"
        self.db_path = self.data_dir / "citelens.db"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.pdf_dir.mkdir(parents=True, exist_ok=True)

        self.embedder = embedder if embedder is not None else create_embedder()
        self._write_lock = threading.Lock()
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA busy_timeout = 30000;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._write_lock, self._connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    pdf_path TEXT NOT NULL,
                    page_count INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    is_sample INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    page INTEGER NOT NULL,
                    bbox_json TEXT NOT NULL,
                    text TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    FOREIGN KEY(doc_id) REFERENCES documents(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id, chunk_index);

                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    chunk_id UNINDEXED,
                    doc_id UNINDEXED,
                    text,
                    tokenize='porter unicode61'
                );
                """
            )

    def count_documents(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM documents").fetchone()
            return int(row["cnt"]) if row else 0

    def list_documents(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, title, filename, pdf_path, page_count, chunk_count, created_at, is_sample
                FROM documents
                ORDER BY is_sample DESC, created_at DESC
                """
            ).fetchall()
            return [self._row_to_doc(r) for r in rows]

    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT id, title, filename, pdf_path, page_count, chunk_count, created_at, is_sample
                FROM documents
                WHERE id = ?
                """,
                (doc_id,),
            ).fetchone()
            return self._row_to_doc(row) if row else None

    def get_chunks(self, doc_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, doc_id, chunk_index, page, bbox_json, text
                FROM chunks
                WHERE doc_id = ?
                ORDER BY chunk_index ASC
                """,
                (doc_id,),
            ).fetchall()
            return [
                {
                    "id": r["id"],
                    "doc_id": r["doc_id"],
                    "chunk_index": int(r["chunk_index"]),
                    "page": int(r["page"]),
                    "bbox": json.loads(r["bbox_json"]),
                    "text": r["text"],
                }
                for r in rows
            ]

    def add_document(
        self,
        pdf_bytes: bytes,
        filename: str,
        parsed: ParsedDocument | None = None,
        *,
        is_sample: bool = False,
    ) -> dict[str, Any]:
        """Persist raw PDF, parse into spatial chunks, embed, and index into SQLite + FTS5."""
        if parsed is None:
            parsed = parse_pdf_bytes(pdf_bytes, filename=filename)

        doc_id = uuid.uuid4().hex[:12]
        safe_name = Path(filename).name or f"{doc_id}.pdf"
        pdf_path = self.pdf_dir / f"{doc_id}.pdf"
        pdf_path.write_bytes(pdf_bytes)

        try:
            texts = [c.text for c in parsed.chunks]
            embeddings = self.embedder.embed_texts(texts, is_query=False)
            created_at = datetime.now(timezone.utc).isoformat()

            with self._write_lock, self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO documents (id, title, filename, pdf_path, page_count, chunk_count, created_at, is_sample)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        doc_id,
                        parsed.title,
                        safe_name,
                        str(pdf_path),
                        parsed.page_count,
                        len(parsed.chunks),
                        created_at,
                        1 if is_sample else 0,
                    ),
                )

                chunk_rows = []
                fts_rows = []
                for chunk, emb in zip(parsed.chunks, embeddings):
                    chunk_id = f"{doc_id}_c{chunk.chunk_index}"
                    chunk_rows.append(
                        (
                            chunk_id,
                            doc_id,
                            chunk.chunk_index,
                            chunk.page,
                            json.dumps(chunk.bbox),
                            chunk.text,
                            json.dumps(emb),
                        )
                    )
                    fts_rows.append((chunk_id, doc_id, chunk.text))

                conn.executemany(
                    """
                    INSERT INTO chunks (id, doc_id, chunk_index, page, bbox_json, text, embedding_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    chunk_rows,
                )
                conn.executemany(
                    "INSERT INTO chunks_fts (chunk_id, doc_id, text) VALUES (?, ?, ?)",
                    fts_rows,
                )
        except Exception:
            try:
                pdf_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise

        return {
            "id": doc_id,
            "title": parsed.title,
            "filename": safe_name,
            "pdf_path": str(pdf_path),
            "page_count": parsed.page_count,
            "chunk_count": len(parsed.chunks),
            "created_at": created_at,
            "is_sample": is_sample,
        }

    def delete_document(self, doc_id: str) -> bool:
        doc = self.get_document(doc_id)
        if not doc:
            return False
        with self._write_lock, self._connect() as conn:
            conn.execute("DELETE FROM chunks_fts WHERE doc_id = ?", (doc_id,))
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
        pdf_path = Path(doc["pdf_path"])
        if pdf_path.is_file():
            try:
                pdf_path.unlink()
            except OSError:
                pass
        return True

    def seed_sample_if_empty(self) -> dict[str, Any] | None:
        """Auto-seed the built-in 4-page academic sample PDF when the DB is empty."""
        if self.count_documents() > 0:
            return None
        pdf_bytes = generate_sample_pdf_bytes()
        return self.add_document(pdf_bytes, SAMPLE_FILENAME, is_sample=True)

    def search_hybrid(self, doc_id: str, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Hybrid BM25 (SQLite FTS5) + Dense Cosine Similarity fused via Reciprocal Rank Fusion."""
        return self.search_hybrid_multi(query=query, doc_ids=[doc_id], top_k=top_k)

    def search_hybrid_multi(
        self,
        query: str,
        doc_ids: list[str] | None = None,
        top_k: int = 6,
    ) -> list[dict[str, Any]]:
        """Hybrid BM25 + Dense RRF search across one, selected, or all indexed PDFs."""
        filtered_ids: list[str] | None = None
        if doc_ids is not None:
            filtered_ids = list(dict.fromkeys(d for d in doc_ids if d))
            if not filtered_ids:
                return []

        fts_limit = max(top_k * 5, 30)

        with self._connect() as conn:
            if filtered_ids is not None:
                placeholders = ", ".join("?" for _ in filtered_ids)
                chunk_rows = conn.execute(
                    f"""
                    SELECT c.id, c.doc_id, d.title AS doc_title, c.chunk_index, c.page,
                           c.bbox_json, c.text, c.embedding_json
                    FROM chunks c
                    JOIN documents d ON c.doc_id = d.id
                    WHERE c.doc_id IN ({placeholders})
                    ORDER BY c.doc_id ASC, c.chunk_index ASC
                    """,
                    filtered_ids,
                ).fetchall()
            else:
                chunk_rows = conn.execute(
                    """
                    SELECT c.id, c.doc_id, d.title AS doc_title, c.chunk_index, c.page,
                           c.bbox_json, c.text, c.embedding_json
                    FROM chunks c
                    JOIN documents d ON c.doc_id = d.id
                    ORDER BY c.doc_id ASC, c.chunk_index ASC
                    """
                ).fetchall()

            if not chunk_rows:
                return []

            # 1. BM25 lexical ranking via SQLite FTS5
            bm25_ranks: dict[str, int] = {}
            fts_query = _build_fts_query(query)
            if fts_query:
                try:
                    if filtered_ids is not None:
                        placeholders = ", ".join("?" for _ in filtered_ids)
                        fts_rows = conn.execute(
                            f"""
                            SELECT chunk_id, bm25(chunks_fts) AS bm25_score
                            FROM chunks_fts
                            WHERE doc_id IN ({placeholders}) AND chunks_fts MATCH ?
                            ORDER BY bm25_score ASC
                            LIMIT ?
                            """,
                            [*filtered_ids, fts_query, fts_limit],
                        ).fetchall()
                    else:
                        fts_rows = conn.execute(
                            """
                            SELECT chunk_id, bm25(chunks_fts) AS bm25_score
                            FROM chunks_fts
                            WHERE chunks_fts MATCH ?
                            ORDER BY bm25_score ASC
                            LIMIT ?
                            """,
                            (fts_query, fts_limit),
                        ).fetchall()
                    for rank_idx, r in enumerate(fts_rows, start=1):
                        bm25_ranks[r["chunk_id"]] = rank_idx
                except sqlite3.OperationalError:
                    bm25_ranks = {}

        # 2. Dense cosine similarity ranking
        query_vec = self.embedder.embed_texts([query], is_query=True)[0]
        dense_scored: list[tuple[str, float]] = []
        chunk_map: dict[str, dict[str, Any]] = {}

        for r in chunk_rows:
            cid = r["id"]
            emb = json.loads(r["embedding_json"])
            if len(emb) != len(query_vec):
                emb = self.embedder.embed_texts([r["text"]], is_query=False)[0]
            sim = _cosine_sim(query_vec, emb)
            dense_scored.append((cid, sim))
            chunk_map[cid] = {
                "id": cid,
                "doc_id": r["doc_id"],
                "doc_title": r["doc_title"],
                "chunk_index": int(r["chunk_index"]),
                "page": int(r["page"]),
                "bbox": json.loads(r["bbox_json"]),
                "text": r["text"],
            }

        dense_scored.sort(key=lambda item: item[1], reverse=True)
        dense_ranks = {cid: rank_idx for rank_idx, (cid, _) in enumerate(dense_scored, start=1)}

        # 3. Reciprocal Rank Fusion (RRF)
        fused: list[dict[str, Any]] = []
        for cid, chunk_data in chunk_map.items():
            b_rank = bm25_ranks.get(cid)
            d_rank = dense_ranks.get(cid)
            rrf_score = 0.0
            if b_rank is not None:
                rrf_score += 1.0 / (RRF_K + b_rank)
            if d_rank is not None:
                rrf_score += 1.0 / (RRF_K + d_rank)

            fused.append(
                {
                    **chunk_data,
                    "score": round(rrf_score, 6),
                    "bm25_rank": b_rank,
                    "dense_rank": d_rank,
                }
            )

        fused.sort(key=lambda item: (-item["score"], item["doc_id"], item["chunk_index"]))
        return fused[: max(1, top_k)]

    @staticmethod
    def _row_to_doc(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "title": row["title"],
            "filename": row["filename"],
            "pdf_path": row["pdf_path"],
            "page_count": int(row["page_count"]),
            "chunk_count": int(row["chunk_count"]),
            "created_at": row["created_at"],
            "is_sample": bool(row["is_sample"]),
        }
