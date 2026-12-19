"""Lightweight stdio JSON-RPC 2.0 MCP Server for Federated Scientific Delta Mesh."""

from __future__ import annotations

import json
import sys
from typing import Any, Dict, List

from .connectors import ArxivDeltaConnector, BiorxivDeltaConnector, OpenAlexDeltaConnector
from .core import DeltaRecord, FederatedDeltaMesh


class DeltaMeshMCPServer:
    """Exposes FederatedDeltaMesh operations as standard MCP tools."""

    TOOLS = [
        {
            "name": "ingest_delta",
            "description": "Ingest a confirmed, null, or refuted scientific observation into the Delta Mesh.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "source": {"type": "string"},
                    "domain": {"type": "string"},
                    "features": {"type": "array", "items": {"type": "number"}},
                    "outcome_value": {"type": "number"},
                    "outcome_status": {"type": "string", "enum": ["CONFIRMED", "NULL_RESULT", "REFUTED"]},
                    "provenance_uri": {"type": "string"},
                    "prior_prediction": {"type": "number"},
                },
                "required": ["source", "domain", "features", "outcome_value", "outcome_status", "provenance_uri"],
            },
        },
        {
            "name": "poll_live_feeds",
            "description": "Poll live arXiv, bioRxiv, or OpenAlex APIs and ingest scientific deltas.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "provider": {"type": "string", "enum": ["arxiv", "biorxiv", "openalex"]},
                    "query": {"type": "string"},
                    "max_results": {"type": "integer"},
                },
                "required": ["provider"],
            },
        },
        {
            "name": "query_contradictions",
            "description": "Return empirical records that contradicted surrogate predictions.",
            "inputSchema": {"type": "object", "properties": {}},
        },
        {
            "name": "pull_recalibration_batch",
            "description": "Fetch prioritized DeltaRecords for Step 4 oracle recalibration.",
            "inputSchema": {
                "type": "object",
                "properties": {"max_items": {"type": "integer"}},
            },
        },
    ]

    def __init__(self, mesh: FederatedDeltaMesh | None = None) -> None:
        self.mesh = mesh or FederatedDeltaMesh()

    def handle_request(self, req: Dict[str, Any]) -> Dict[str, Any]:
        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "serverInfo": {"name": "epistemic-delta-mesh", "version": "0.1.0"},
                    "capabilities": {"tools": {}},
                },
            }

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": self.TOOLS}}

        if method == "tools/call":
            name = params.get("name")
            args = params.get("arguments") or {}
            try:
                payload = self._dispatch_tool(name, args)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": [{"type": "text", "text": json.dumps(payload)}]},
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32000, "message": str(exc)},
                }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def _dispatch_tool(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        if name == "ingest_delta":
            rec = DeltaRecord(
                source=args["source"],
                domain=args["domain"],
                features=tuple(float(v) for v in args["features"]),
                outcome_value=float(args["outcome_value"]),
                outcome_status=args["outcome_status"],
                provenance_uri=args["provenance_uri"],
            )
            is_new = self.mesh.ingest(rec, prior_prediction=args.get("prior_prediction"))
            return {
                "ingested": is_new,
                "hypothesis_hash": rec.hypothesis_hash,
                "mesh_size": len(self.mesh),
                "contradictions_logged": self.mesh.contradictions_logged,
            }

        if name == "poll_live_feeds":
            provider = args["provider"]
            max_results = int(args.get("max_results", 5))
            query = args.get("query", "cat:q-bio.BM" if provider == "arxiv" else "protein design")
            if provider == "arxiv":
                recs = ArxivDeltaConnector().fetch(query=query, max_results=max_results)
            elif provider == "biorxiv":
                recs = BiorxivDeltaConnector().fetch(max_results=max_results)
            elif provider == "openalex":
                recs = OpenAlexDeltaConnector().fetch(search=query, max_results=max_results)
            else:
                raise ValueError(f"Unknown provider: {provider}")
            added = sum(1 for r in recs if self.mesh.ingest(r))
            return {"provider": provider, "fetched": len(recs), "added": added, "mesh_size": len(self.mesh)}

        if name == "query_contradictions":
            items: List[Dict[str, Any]] = [
                {
                    "hypothesis_hash": c.hypothesis_hash,
                    "prior_prediction": c.prior_prediction,
                    "outcome_value": c.outcome_value,
                    "delta_error": c.delta_error,
                    "outcome_status": c.outcome_status,
                    "provenance_uri": c.provenance_uri,
                }
                for c in self.mesh.contradictions
            ]
            return {"count": len(items), "contradictions": items}

        if name == "pull_recalibration_batch":
            batch = self.mesh.pull_recalibration_batch(max_items=int(args.get("max_items", 64)))
            return {
                "count": len(batch),
                "records": [
                    {
                        "source": r.source,
                        "domain": r.domain,
                        "features": list(r.features),
                        "outcome_value": r.outcome_value,
                        "outcome_status": r.outcome_status,
                        "provenance_uri": r.provenance_uri,
                    }
                    for r in batch
                ],
            }

        raise ValueError(f"Unknown tool: {name}")


def main() -> None:
    server = DeltaMeshMCPServer()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        resp = server.handle_request(json.loads(line))
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
