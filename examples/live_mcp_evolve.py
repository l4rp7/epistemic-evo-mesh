"""
Live MCP + Epistemic Evolution Runner
=====================================
Spawns the stdio JSON-RPC 2.0 `epistemic-mcp` server as a real subprocess,
polls live bioRxiv and arXiv q-bio.BM feeds, ingests deltas into the
Federated Scientific Delta Mesh, and recalibrates the K-Oracle Committee.

Usage:
    python3 examples/live_mcp_evolve.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from epistemic_evo_mesh.core import DeltaRecord, EpistemicOracleCommittee


def rpc_call(proc: subprocess.Popen, req_id: int, method: str, params: dict | None = None) -> dict:
    payload = {"jsonrpc": "2.0", "id": req_id, "method": method}
    if params is not None:
        payload["params"] = params
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(json.dumps(payload) + "\n")
    proc.stdin.flush()
    line = proc.stdout.readline()
    return json.loads(line)


def main() -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    proc = subprocess.Popen(
        [sys.executable, "-m", "epistemic_evo_mesh.mcp_server"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        init = rpc_call(proc, 1, "initialize")
        print("MCP Initialized:", init["result"]["serverInfo"])

        tools = rpc_call(proc, 2, "tools/list")
        print("MCP Tools:", [t["name"] for t in tools["result"]["tools"]])

        # Poll live arXiv q-bio.BM and bioRxiv feeds through MCP
        for idx, (provider, query) in enumerate(
            [("openalex", "antimicrobial peptide"), ("arxiv", "cat:q-bio.BM"), ("biorxiv", "biology")], start=3
        ):
            resp = rpc_call(
                proc,
                idx,
                "tools/call",
                {
                    "name": "poll_live_feeds",
                    "arguments": {"provider": provider, "query": query, "max_results": 5},
                },
            )
            if "error" in resp:
                print(f"[{provider}] Poll warning: {resp['error']['message']}")
            else:
                body = json.loads(resp["result"]["content"][0]["text"])
                print(f"[{provider}] Live MCP poll ->", body)

        # Pull recalibration batch over MCP and update K-Oracle Committee
        batch_resp = rpc_call(
            proc,
            10,
            "tools/call",
            {"name": "pull_recalibration_batch", "arguments": {"max_items": 32}},
        )
        batch_data = json.loads(batch_resp["result"]["content"][0]["text"])
        records = [
            DeltaRecord(
                source=r["source"],
                domain=r["domain"],
                features=tuple(r["features"]),
                outcome_value=float(r["outcome_value"]),
                outcome_status=r["outcome_status"],
                provenance_uri=r["provenance_uri"],
            )
            for r in batch_data["records"]
        ]
        print(f"Pulled {len(records)} live DeltaRecords via MCP:")
        for r in records[:4]:
            print(f"  - [{r.source}] {r.outcome_status:11s} | {r.provenance_uri}")

        if records:
            committee = EpistemicOracleCommittee(in_dim=len(records[0].features), num_oracles=5)
            loss = committee.recalibrate(records, steps=80)
            print(f"Step 4 Committee Recalibrated on live feeds | loss={loss:.4f} (backend={committee.backend})")
    finally:
        proc.terminate()
        proc.wait(timeout=5)


if __name__ == "__main__":
    main()
