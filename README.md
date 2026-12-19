# epistemic-evo-mesh

Disagreement-aware evolutionary discovery loop + Federated Scientific Delta Mesh designed as a drop-in evaluator for **OpenEvolve** and **ShinkaEvolve**.

## Architecture

1. **K-Oracle Epistemic Committee (`core.py`)**: Ensemble of independent surrogate models with **Randomized Prior Networks** (Osband et al.) producing calibrated mean utility $\mu(x)$ and epistemic disagreement $\sigma_{\text{ep}}(x)$. Automatically uses PyTorch when installed, falling back cleanly to pure NumPy.
2. **Dual-Track Routing (`core.py`)**:
   - *In-silico evolution* maximizes conservative score $J_{\text{safe}}(x) = \mu(x) - \beta \sigma_{\text{ep}}(x)$ to block simulator reward-hacking.
   - *Active falsification* ranks high-disagreement frontier hypotheses by $J_{\text{lab}}(x) = \mu(x) + \gamma \sigma_{\text{ep}}(x)$ for expensive high-fidelity simulation or wet-lab testing.
3. **Federated Scientific Delta Mesh (`connectors.py`, `mcp_server.py`)**: Zero-copy streaming delta bus ingesting `CONFIRMED`, `NULL_RESULT`, and `REFUTED` records from **bioRxiv**, **arXiv**, and **OpenAlex** APIs, exposed via a lightweight JSON-RPC 2.0 **MCP server**.
4. **Real Biophysical Testbed (`peptide_domain.py`, `benchmarks/run_peptide_benchmark.py`)**: 20-amino-acid *de novo* amphipathic peptide optimization benchmark (Kyte-Doolittle hydropathy, Eisenberg helical hydrophobic moment $\mu_H$, net charge at pH 7.4, Boman binding index) comparing Naive Single-Oracle vs. Epistemic Dual-Track evolution.

## Quickstart

```bash
pip install -e .
python3 benchmarks/run_peptide_benchmark.py
python3 -m unittest discover -s tests -v
```

## OpenEvolve / ShinkaEvolve Hook

Point your OpenEvolve or ShinkaEvolve config evaluator at `src/epistemic_evo_mesh/openevolve_hook.py`:

```python
from epistemic_evo_mesh.openevolve_hook import evaluate
metrics = evaluate("path/to/candidate_program.py")
```

## Running the MCP Server

```bash
python3 -m epistemic_evo_mesh.mcp_server
```

Exposes four MCP tools over stdio JSON-RPC 2.0:
- `ingest_delta` — push a verified or `NULL_RESULT` observation into the mesh
- `poll_live_feeds` — fetch recent bioRxiv, arXiv, or OpenAlex deltas
- `query_contradictions` — inspect empirical records that refuted surrogate predictions
- `pull_recalibration_batch` — fetch prioritized deltas for Step 4 oracle recalibration
