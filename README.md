# CiteLens v0.2 — Local NotebookLM, Agentic Deep Research & Verifiable PDF Workspace

[![CI](https://github.com/tyfuser/citelens/actions/workflows/ci.yml/badge.svg)](https://github.com/tyfuser/citelens/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab?style=flat-square&logo=python&logoColor=white)](backend/pyproject.toml)
[![React 19 + TS](https://img.shields.io/badge/React_19-TypeScript_%2B_Tailwind_v4-3178c6?style=flat-square&logo=typescript&logoColor=white)](frontend/package.json)
[![MCP Native](https://img.shields.io/badge/MCP-Native_stdio_Server-8b5cf6?style=flat-square)](#native-mcp-server)
[![License: MIT](https://img.shields.io/badge/License-MIT-10b981?style=flat-square)](LICENSE)

**Drop any PDF research paper → run Quick QA or Multi-Hop Agentic Deep Research across your library → click any inline `[p.X · #Y]` citation to jump straight to the exact page and glowing bounding-box highlight on the original PDF, backed by claim-level numeric & polarity verification and live Context Engineering telemetry.**

![CiteLens v0.2 Live 3-Pane Workspace](docs/hero_citelens.png)

---

## What's in CiteLens v0.2

1. **Agentic Deep Research (`POST /api/research/stream`)** — Toggle between **`Quick QA`** and **`Deep Research`** (`This PDF` or `All Library`). Decomposes complex queries into targeted sub-questions, executes multi-hop hybrid search with **per-hop top-1 reservation** (preventing RRF evidence starvation), streams live hop progress + latency, and synthesizes cross-document reports with unambiguous full-ID citations.
2. **Spatial PDF Parsing (`PyMuPDF`) & Interactive `PDF.js` Viewer** — Extracts 1-indexed page numbers and normalized `[x0, y0, x1, y1]` bounding boxes with **2-column academic layout detection**. Renders crisp HiDPI canvases with automatic **Fit-Width** scaling, `IntersectionObserver` lazy page loading, offline bundled `pdf.worker.min.mjs`, and animated amber bounding-box overlays on every citation click.
3. **Context Engineering Budget Meter (`ContextMeter`)** — Live stacked token-budget telemetry (`System` · `Evidence` · `History` · `Query` vs context window), KV prefix-cache stability check (`Source Passages` ordered ahead of volatile queries), and `Context Rot` risk indicator.
4. **Claim-Level Grounding, Numeric & Polarity Audit** — Audits every sentence for missing/mismatched page citations, ambiguous cross-doc numeric tags, **fabricated statistics & percentages**, and **clause-level polarity flips**.
5. **Study Studio** — 1-click **Executive Summary**, **3D-Flip Study Flashcards**, and **Structured Outline**, with every item linked directly back to its exact PDF page and bounding box.
6. **Native MCP Server (`python -m citelens.mcp_server`)** — Zero-dep JSON-RPC 2.0 stdio server exposing `list_papers`, `search_papers`, and `verify_claim` to Claude Code, Cursor, and Antigravity (with 1-click copyable `mcpServers` JSON in **Model Settings → MCP Server**).
7. **Hardened Full-Stack Security** — Fail-closed SSRF guard (IPv4-mapped IPv6, cloud metadata `169.254.169.254`, private RFC1918 ranges), strict isolation of server `OPENAI_API_KEY` from caller-supplied `base_url`, session-only frontend API key storage, threadpool offloading, and multi-stage non-root Docker deployment.

---

## Architecture

```mermaid
flowchart LR
  subgraph FE["Frontend (React 19 + TS + Tailwind v4 + PDF.js)"]
    SB["Sidebar<br/>PDF Upload & Library"]
    PV["PdfViewer<br/>HiDPI Fit-Width Canvas + BBox Overlay"]
    CP["ChatPane & StudioPane<br/>Quick QA / Deep Research + ContextMeter + Flashcards"]
  end

  subgraph BE["Backend (FastAPI + Uvicorn + SQLite + MCP)"]
    PP["PyMuPDF Parser<br/>2-Col Reading Order + Normalized BBoxes"]
    DB[("SQLite + FTS5<br/>BM25 + BGE Hybrid RRF")]
    DR["Deep Research & Context Meter<br/>Multi-Hop Planner + Per-Hop Reservation"]
    VR["Claim Verifier<br/>Page/ID + Numeric + Polarity Audit"]
    MCP["MCP stdio Server<br/>list_papers · search_papers · verify_claim"]
  end

  SB -->|POST /api/documents/upload| PP --> DB
  PV -->|GET /api/documents/id/pdf| DB
  CP -->|SSE /api/chat/stream & /api/research/stream| DR --> DB
  DR --> VR --> CP
  CP -.->|Click [p.X · #Y]| PV
  MCP --> DB
```

---

## Quick Start

### Option 1: Docker Compose (Single Command)

```bash
git clone https://github.com/tyfuser/citelens.git
cd citelens
docker compose up --build
```

Open **http://localhost:8000** — CiteLens auto-seeds a 4-page sample academic paper so you can test PDF rendering, Deep Research multi-hop synthesis, bounding-box citation jump, Context Meter, and flashcards immediately.

### Option 2: Local Development

```bash
# 1. Install backend dependencies
cd backend
pip install -e ".[dev]"

# 2. Build the React 19 + TypeScript + PDF.js frontend
cd ../frontend
npm ci && npm run build

# 3. Launch FastAPI serving both API and built UI on :8000
cd ..
PYTHONPATH=backend/src uvicorn citelens.main:app --host 127.0.0.1 --port 8000
```

### Native MCP Server

```json
{
  "mcpServers": {
    "citelens": {
      "command": "python3",
      "args": ["-m", "citelens.mcp_server"],
      "env": {
        "PYTHONPATH": "/path/to/citelens/backend/src"
      }
    }
  }
}
```

---

## Verification

```bash
# Backend unit & integration tests (21 tests)
PYTHONPATH=backend/src pytest backend/tests -v

# Frontend TypeScript check & production build
cd frontend && npx tsc --noEmit && npm run build
```

---

## License

MIT © [Yifan Tang](https://github.com/tyfuser)
