# CiteLens — Local NotebookLM & Verifiable PDF Research Workspace

[![CI](https://github.com/tyfuser/citelens/actions/workflows/ci.yml/badge.svg)](https://github.com/tyfuser/citelens/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab?style=flat-square&logo=python&logoColor=white)](backend/pyproject.toml)
[![React 19 + TS](https://img.shields.io/badge/React_19-TypeScript_%2B_Tailwind_v4-3178c6?style=flat-square&logo=typescript&logoColor=white)](frontend/package.json)
[![License: MIT](https://img.shields.io/badge/License-MIT-10b981?style=flat-square)](LICENSE)

**Drop any PDF research paper → ask questions with real-time streaming answers → click any inline `[p.X · #Y]` citation to jump straight to the exact page and glowing bounding-box highlight on the original PDF, backed by claim-level numeric & polarity verification.**

Built as a clean, self-hosted, privacy-first alternative to NotebookLM that works out-of-the-box offline (SQLite FTS5 + local PyTorch BGE + extractive synthesis) and plugs into **OpenAI**, **DeepSeek**, **Ollama**, or local **`paged-infer`** with one setting.

---

## Why CiteLens?

Most open-source RAG demos either dump raw text without showing *where* in the PDF a claim came from, or silently pass hallucinated statistics and flipped conclusions. **CiteLens** closes the full end-to-end loop:

1. **Spatial PDF Parsing (`PyMuPDF`)** — Extracts 1-indexed page numbers and normalized `[x0, y0, x1, y1]` bounding boxes with **2-column academic layout detection** so left/right columns never interleave or merge across the gutter.
2. **Interactive `PDF.js` Viewer + Bounding-Box Jump** — High-DPI canvas rendering with automatic **Fit-Width** scaling, `IntersectionObserver` lazy page loading, offline bundled `pdf.worker.min.mjs`, and animated amber bounding-box overlays when clicking any citation or Study Studio item.
3. **Hybrid Retrieval (`SQLite FTS5` + Pure-PyTorch `BAAI/bge-small-en-v1.5`)** — Combines stopword-cleaned BM25 and dense cosine similarity via **Reciprocal Rank Fusion (RRF)** with zero external vector-DB infrastructure required.
4. **Claim-Level Grounding & Numeric/Polarity Audit** — Audits every sentence in the streamed answer for:
   - Missing or mismatched `[p.X · #Y]` page/chunk citations
   - **Fabricated statistics & percentages** (every number in a claim must appear in its cited source chunk)
   - **Negation & directional polarity flips** (even on trade-off sentences)
5. **Study Studio** — 1-click **Executive Summary**, **3D-Flip Study Flashcards**, and **Structured Outline**, with every bullet and flashcard linked directly back to its exact PDF page and bounding box.
6. **Hardened Full-Stack Security** — SSRF & cloud-metadata blocking (`169.254.169.254`, private RFC1918 ranges), strict prevention of server `OPENAI_API_KEY` forwarding to caller-supplied `base_url`s, path-traversal guards, threadpool offloading for blocking PDF/PyTorch ops, and multi-stage non-root Docker deployment.

---

## Architecture

```mermaid
flowchart LR
  subgraph FE["Frontend (React 19 + TS + Tailwind v4 + PDF.js)"]
    SB["Sidebar<br/>PDF Upload & Library"]
    PV["PdfViewer<br/>HiDPI Canvas + BBox Overlay"]
    CP["ChatPane & StudioPane<br/>SSE Stream + Citation Pills + Flashcards"]
  end

  subgraph BE["Backend (FastAPI + Uvicorn + SQLite)"]
    PP["PyMuPDF Parser<br/>2-Col Reading Order + Normalized BBoxes"]
    DB[("SQLite + FTS5<br/>BM25 + Dense RRF")]
    LLM["Streaming Synthesizer<br/>OpenAI / DeepSeek / Ollama / paged-infer"]
    VR["Claim Verifier<br/>Page/ID + Numeric + Polarity Audit"]
  end

  SB -->|POST /api/documents/upload| PP --> DB
  PV -->|GET /api/documents/id/pdf| DB
  CP -->|POST /api/chat/stream SSE| DB --> LLM --> VR --> CP
  CP -.->|Click [p.X · #Y]| PV
```

---

## Quick Start

### Option 1: Docker Compose (Recommended — Single Command)

```bash
git clone https://github.com/tyfuser/citelens.git
cd citelens
docker compose up --build
```

Open **http://localhost:8000** — CiteLens auto-seeds a 4-page sample academic paper so you can test PDF rendering, bounding-box citation jump, grounding audit, and flashcards in 10 seconds, or drag-and-drop your own PDFs immediately.

### Option 2: Local Development (Backend + Frontend)

```bash
# 1. Install backend dependencies
cd backend
pip install -e ".[dev]"

# 2. Build the React + TypeScript + PDF.js frontend
cd ../frontend
npm ci && npm run build

# 3. Launch FastAPI serving both API and built UI on :8000
cd ..
PYTHONPATH=backend/src uvicorn citelens.main:app --host 127.0.0.1 --port 8000
```

For hot-reload frontend development, run `npm run dev` inside `frontend/` (proxies `/api` to `http://127.0.0.1:8000`).

### Connecting an LLM (Optional)

Click **Model Settings** in the bottom-left sidebar (or set environment variables):

```bash
export OPENAI_API_KEY="sk-..."
export OPENAI_BASE_URL="https://api.openai.com/v1"   # or DeepSeek / Ollama / paged-infer
export OPENAI_MODEL="gpt-4o-mini"
export CITELENS_ALLOW_LOCAL_LLM=1                    # allow localhost Ollama / paged-infer
```

---

## Project Layout

```text
citelens/
├── backend/
│   ├── src/citelens/
│   │   ├── main.py          # FastAPI routes, SSE streaming, static UI mount
│   │   ├── pdf_parser.py    # PyMuPDF 2-column spatial parser & normalized bboxes
│   │   ├── store.py         # SQLite FTS5 + Pure-PyTorch BGE hybrid RRF store
│   │   ├── llm.py           # OpenAI-compatible SSE + extractive synthesis + Studio
│   │   ├── verifier.py      # Claim-level citation, numeric & polarity verifier
│   │   └── sample_pdf.py    # Auto-seeded 4-page academic paper generator
│   └── tests/test_backend.py
├── frontend/
│   └── src/
│       ├── App.tsx          # 3-pane workspace, theme toggle, highlight orchestration
│       └── components/      # Sidebar, PdfViewer, ChatPane, StudioPane, SettingsModal
├── Dockerfile               # Multi-stage Node 22 + Python 3.12 non-root image
├── docker-compose.yml
└── .github/workflows/ci.yml # Backend pytest + Frontend TypeScript/Vite CI
```

---

## Running Tests

```bash
# Backend unit & integration tests (12 tests)
PYTHONPATH=backend/src pytest backend/tests -v

# Frontend TypeScript check & production build
cd frontend && npx tsc --noEmit && npm run build
```

---

## License

MIT © [Yifan Tang](https://github.com/tyfuser)
