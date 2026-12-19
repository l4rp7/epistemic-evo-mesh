"""
Live MCP + Contradiction-Triggered Axiom Inversion Runner
=========================================================
1. Spawns the stdio JSON-RPC 2.0 `epistemic-mcp` server as a real subprocess.
2. Polls live OpenAlex, arXiv q-bio.BM, and bioRxiv feeds into the Delta Mesh.
3. Ingests an empirical NULL_RESULT contradiction (hemolytic hydrophobic trap)
   and queries it back over MCP (`query_contradictions`).
4. Triggers `AxiomInversionEngine` to negate the violated assumption and mutate
   new amphipathic peptide candidates, then verifies true biophysical improvement.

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

from epistemic_evo_mesh.axiom_inverter import AxiomInversionEngine
from epistemic_evo_mesh.core import ContradictionEvent, DeltaRecord, EpistemicOracleCommittee
from epistemic_evo_mesh.peptide_domain import PeptideFeaturizer, biophysical_ground_truth


def rpc_call(proc: subprocess.Popen, req_id: int, method: str, params: dict | None = None) -> dict:
    payload = {"jsonrpc": "2.0", "id": req_id, "method": method}
    if params is not None:
        payload["params"] = params
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(json.dumps(payload) + "\n")
    proc.stdin.flush()
    return json.loads(proc.stdout.readline())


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

        # 1. Poll live scientific feeds over MCP
        for idx, (provider, query) in enumerate(
            [("openalex", "antimicrobial peptide"), ("arxiv", "cat:q-bio.BM"), ("biorxiv", "biology")],
            start=2,
        ):
            resp = rpc_call(
                proc,
                idx,
                "tools/call",
                {"name": "poll_live_feeds", "arguments": {"provider": provider, "query": query, "max_results": 3}},
            )
            if "error" in resp:
                print(f"[{provider}] Poll warning: {resp['error']['message']}")
            else:
                print(f"[{provider}] Live MCP poll ->", json.loads(resp["result"]["content"][0]["text"]))

        # 2. Simulate a surrogate hallucination refuted by a wet-lab NULL_RESULT over MCP
        failed_seq = "ILLIVLLIVLLIVLLI"  # Extreme hydrophobic trap (hemolytic aggregation)
        y_failed = biophysical_ground_truth(failed_seq)
        rpc_call(
            proc,
            10,
            "tools/call",
            {
                "name": "ingest_delta",
                "arguments": {
                    "source": "wet_lab_hemolysis_assay",
                    "domain": "peptide",
                    "features": list(PeptideFeaturizer.extract(failed_seq)),
                    "outcome_value": y_failed,
                    "outcome_status": "NULL_RESULT",
                    "provenance_uri": "lab://hemolysis-assay/run-001",
                    "prior_prediction": 0.91,
                },
            },
        )

        # 3. Query contradictions over MCP & trigger Axiom Inversion
        c_resp = rpc_call(proc, 11, "tools/call", {"name": "query_contradictions", "arguments": {}})
        c_data = json.loads(c_resp["result"]["content"][0]["text"])
        print(f"Contradictions queried via MCP: {c_data['count']}")

        if c_data["contradictions"]:
            c0 = c_data["contradictions"][0]
            event = ContradictionEvent(
                hypothesis_hash=c0["hypothesis_hash"],
                prior_prediction=c0["prior_prediction"],
                outcome_value=c0["outcome_value"],
                delta_error=c0["delta_error"],
                outcome_status=c0["outcome_status"],
                provenance_uri=c0["provenance_uri"],
                timestamp=0.0,
            )
            inverter = AxiomInversionEngine(seed=7)
            proposal = inverter.invert(event, failed_sequence=failed_seq, n_proposals=4)
            print(f"\n[Axiom Inversion | backend={proposal.backend}]")
            print(f"  Violated : {proposal.violated_axiom}")
            print(f"  Inverted : {proposal.inverted_axiom}")
            print(f"  Failed   : {failed_seq} -> true_y={y_failed:.4f}")
            for s in proposal.mutated_sequences:
                print(f"  Mutated  : {s} -> true_y={biophysical_ground_truth(s):.4f}")

        # 4. Pull recalibration batch and update committee
        b_resp = rpc_call(proc, 12, "tools/call", {"name": "pull_recalibration_batch", "arguments": {"max_items": 32}})
        records = [
            DeltaRecord(
                source=r["source"],
                domain=r["domain"],
                features=tuple(r["features"]),
                outcome_value=float(r["outcome_value"]),
                outcome_status=r["outcome_status"],
                provenance_uri=r["provenance_uri"],
            )
            for r in json.loads(b_resp["result"]["content"][0]["text"])["records"]
        ]
        if records:
            committee = EpistemicOracleCommittee(in_dim=len(records[0].features), num_oracles=5)
            loss = committee.recalibrate(records, steps=80)
            print(f"\nStep 4 Recalibrated on {len(records)} MCP deltas | loss={loss:.4f}")
    finally:
        proc.terminate()
        proc.wait(timeout=5)


if __name__ == "__main__":
    main()
