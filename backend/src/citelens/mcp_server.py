"""Native zero-dependency MCP stdio server for CiteLens (JSON-RPC 2.0)."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any, TextIO

from .store import CiteLensStore
from .verifier import CITATION_PATTERN, verify_answer

logger = logging.getLogger(__name__)

MCP_PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {
    "name": "citelens",
    "version": "0.2.0",
}

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "list_papers",
        "description": "List all indexed PDF papers in the local CiteLens SQLite library.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "search_papers",
        "description": (
            "Run hybrid BM25 + dense RRF search across one or all indexed PDFs and return "
            "matching passages with exact doc_id, page, and normalized [x0, y0, x1, y1] bboxes."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural language or keyword search query.",
                },
                "doc_id": {
                    "type": "string",
                    "description": "Optional document ID to restrict search to a single paper.",
                },
                "top_k": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 20,
                    "default": 5,
                    "description": "Maximum number of passages to return (1-20).",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "verify_claim",
        "description": (
            "Retrieve top evidence for a claim from a specific paper and run CiteLens's "
            "numeric, polarity, and citation verifier."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "doc_id": {
                    "type": "string",
                    "description": "Document ID of the paper to verify the claim against.",
                },
                "claim": {
                    "type": "string",
                    "description": "Factual claim to audit against the paper.",
                },
            },
            "required": ["doc_id", "claim"],
            "additionalProperties": False,
        },
    },
]


def build_mcp_config(data_dir: Path | None = None) -> dict[str, Any]:
    """Return a ready-to-paste mcpServers JSON configuration snippet and real tool catalog."""
    src_dir = Path(__file__).resolve().parents[1]
    env: dict[str, str] = {"PYTHONPATH": str(src_dir)}
    if data_dir is not None:
        env["CITELENS_DATA_DIR"] = str(Path(data_dir).resolve())

    return {
        "mcpServers": {
            "citelens": {
                "command": sys.executable,
                "args": ["-m", "citelens.mcp_server"],
                "env": env,
            }
        },
        "tools": [
            {"name": t["name"], "description": t["description"]}
            for t in TOOL_DEFINITIONS
        ],
    }


def _jsonrpc_result(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def _tool_response(payload: dict[str, Any], *, is_error: bool = False) -> dict[str, Any]:
    return {
        "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
        "structuredContent": payload,
        "isError": is_error,
    }


class CiteLensMCPServer:
    """In-process and stdio JSON-RPC 2.0 MCP server backed by CiteLensStore."""

    def __init__(self, store: CiteLensStore | None = None) -> None:
        self.store = store if store is not None else CiteLensStore()
        self.store.seed_sample_if_empty()

    def _call_list_papers(self) -> dict[str, Any]:
        docs = self.store.list_documents()
        papers = [
            {
                "id": d["id"],
                "title": d["title"],
                "filename": d["filename"],
                "page_count": d["page_count"],
                "chunk_count": d["chunk_count"],
                "created_at": d["created_at"],
                "is_sample": d["is_sample"],
            }
            for d in docs
        ]
        return _tool_response({"papers": papers, "count": len(papers)})

    def _call_search_papers(self, arguments: dict[str, Any]) -> dict[str, Any]:
        query = str(arguments.get("query") or "").strip()
        if not query:
            return _tool_response({"error": "Missing required parameter: query"}, is_error=True)

        raw_doc_id = arguments.get("doc_id")
        doc_id = str(raw_doc_id).strip() if raw_doc_id is not None and str(raw_doc_id).strip() else None

        raw_top_k = arguments.get("top_k", 5)
        try:
            top_k = max(1, min(20, int(raw_top_k)))
        except (TypeError, ValueError):
            top_k = 5

        if doc_id:
            if self.store.get_document(doc_id) is None:
                return _tool_response({"error": f"Document not found: {doc_id}"}, is_error=True)
            hits = self.store.search_hybrid(doc_id, query, top_k=top_k)
        else:
            hits = self.store.search_hybrid_multi(query, doc_ids=None, top_k=top_k)

        return _tool_response(
            {
                "query": query,
                "doc_id": doc_id,
                "count": len(hits),
                "results": hits,
            }
        )

    def _call_verify_claim(self, arguments: dict[str, Any]) -> dict[str, Any]:
        doc_id = str(arguments.get("doc_id") or "").strip()
        claim = str(arguments.get("claim") or "").strip()
        if not doc_id or not claim:
            return _tool_response(
                {"error": "Missing required parameters: doc_id and claim"},
                is_error=True,
            )

        doc = self.store.get_document(doc_id)
        if doc is None:
            return _tool_response({"error": f"Document not found: {doc_id}"}, is_error=True)

        evidence = self.store.search_hybrid(doc_id, claim, top_k=5)
        if not evidence:
            return _tool_response(
                {
                    "doc_id": doc_id,
                    "doc_title": doc["title"],
                    "claim": claim,
                    "verified": False,
                    "grounded_ratio": 0.0,
                    "claims": [],
                    "matched_chunk": None,
                    "evidence": [],
                }
            )

        matched_chunk: dict[str, Any] | None = None
        if CITATION_PATTERN.search(claim):
            verdict = verify_answer(claim, evidence)
            matched_chunk = evidence[0]
        else:
            # Evaluate the claim against each retrieved candidate chunk so numeric,
            # lexical overlap, and polarity checks audit it against the best passage.
            verdict = None
            for ch in evidence:
                tagged_claim = f"{claim.rstrip('.!?')} [p.{ch['page']} · #{ch['chunk_index']}]."
                candidate_verdict = verify_answer(tagged_claim, evidence)
                if candidate_verdict["verified"]:
                    verdict = candidate_verdict
                    matched_chunk = ch
                    break
                if verdict is None:
                    verdict = candidate_verdict
                    matched_chunk = ch
            assert verdict is not None

        return _tool_response(
            {
                "doc_id": doc_id,
                "doc_title": doc["title"],
                "claim": claim,
                "verified": verdict["verified"],
                "grounded_ratio": verdict["grounded_ratio"],
                "claims": verdict["claims"],
                "matched_chunk": (
                    {
                        "id": matched_chunk["id"],
                        "chunk_index": matched_chunk["chunk_index"],
                        "page": matched_chunk["page"],
                        "bbox": matched_chunk["bbox"],
                        "score": matched_chunk["score"],
                        "text": matched_chunk["text"],
                    }
                    if matched_chunk
                    else None
                ),
                "evidence": [
                    {
                        "id": ch["id"],
                        "chunk_index": ch["chunk_index"],
                        "page": ch["page"],
                        "bbox": ch["bbox"],
                        "score": ch["score"],
                        "text": ch["text"],
                    }
                    for ch in evidence
                ],
            }
        )

    def handle_message(self, message: dict[str, Any]) -> dict[str, Any] | None:
        """Process one JSON-RPC 2.0 request/notification and return a response dict (or None)."""
        if not isinstance(message, dict):
            return _jsonrpc_error(None, -32600, "Invalid Request")

        method = message.get("method")
        req_id = message.get("id")
        raw_params = message.get("params")

        if not isinstance(method, str):
            if req_id is None:
                return None
            return _jsonrpc_error(req_id, -32600, "Invalid Request: missing method")

        # Notifications do not receive JSON-RPC responses
        if method.startswith("notifications/") or req_id is None:
            return None

        if raw_params is not None and not isinstance(raw_params, dict):
            return _jsonrpc_error(req_id, -32602, "Invalid params: must be an object")
        params: dict[str, Any] = raw_params or {}

        if method == "initialize":
            client_version = params.get("protocolVersion")
            protocol_version = str(client_version) if isinstance(client_version, str) and client_version else MCP_PROTOCOL_VERSION
            return _jsonrpc_result(
                req_id,
                {
                    "protocolVersion": protocol_version,
                    "capabilities": {"tools": {}},
                    "serverInfo": SERVER_INFO,
                },
            )

        if method == "ping":
            return _jsonrpc_result(req_id, {})

        if method == "tools/list":
            return _jsonrpc_result(req_id, {"tools": TOOL_DEFINITIONS})

        if method == "tools/call":
            tool_name = params.get("name")
            raw_arguments = params.get("arguments")
            if raw_arguments is not None and not isinstance(raw_arguments, dict):
                return _jsonrpc_error(req_id, -32602, "Tool arguments must be an object")
            arguments: dict[str, Any] = raw_arguments or {}

            if tool_name == "list_papers":
                return _jsonrpc_result(req_id, self._call_list_papers())
            if tool_name == "search_papers":
                return _jsonrpc_result(req_id, self._call_search_papers(arguments))
            if tool_name == "verify_claim":
                return _jsonrpc_result(req_id, self._call_verify_claim(arguments))

            return _jsonrpc_result(
                req_id,
                _tool_response({"error": f"Unknown tool: {tool_name}"}, is_error=True),
            )

        return _jsonrpc_error(req_id, -32601, f"Method not found: {method}")

    def run_stdio(
        self,
        stdin: TextIO | None = None,
        stdout: TextIO | None = None,
    ) -> None:
        """Run the newline-delimited JSON-RPC 2.0 loop over stdin/stdout."""
        in_stream = stdin if stdin is not None else sys.stdin
        out_stream = stdout if stdout is not None else sys.stdout

        for raw_line in in_stream:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                err = _jsonrpc_error(None, -32700, "Parse error")
                out_stream.write(json.dumps(err, ensure_ascii=False) + "\n")
                out_stream.flush()
                continue

            req_id = msg.get("id") if isinstance(msg, dict) else None
            try:
                response = self.handle_message(msg)
            except Exception:
                logger.exception("Unhandled error while processing MCP message")
                response = _jsonrpc_error(req_id, -32603, "Internal server error")
            if response is not None:
                out_stream.write(json.dumps(response, ensure_ascii=False) + "\n")
                out_stream.flush()


def main() -> None:
    server = CiteLensMCPServer()
    server.run_stdio()


if __name__ == "__main__":
    main()
