"""
Drop-in OpenEvolve / ShinkaEvolve evaluator hook.
Expects the candidate Python file to define `CANDIDATE_SEQUENCE: str` (or
`propose_candidate() -> str`). Returns the standard OpenEvolve metrics dict.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Dict

from .core import (
    EpistemicEvaluator,
    EpistemicOracleCommittee,
    FederatedDeltaMesh,
    MAPElitesArchive,
)
from .peptide_domain import PeptideFeaturizer

_MESH = FederatedDeltaMesh()
_COMMITTEE = EpistemicOracleCommittee(in_dim=PeptideFeaturizer.DIM, num_oracles=5)
_ARCHIVE = MAPElitesArchive(grid_bins=8, bounds=(-1.5, 1.5))
_EVALUATOR = EpistemicEvaluator(_COMMITTEE, _MESH, _ARCHIVE)


def _load_candidate_sequence(program_path: str) -> str:
    path = Path(program_path)
    spec = importlib.util.spec_from_file_location("candidate_mod", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load candidate module from {program_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if hasattr(mod, "propose_candidate"):
        return str(mod.propose_candidate())
    if hasattr(mod, "CANDIDATE_SEQUENCE"):
        return str(mod.CANDIDATE_SEQUENCE)
    raise ValueError("Candidate file must define propose_candidate() or CANDIDATE_SEQUENCE.")


def evaluate(program_path: str) -> Dict[str, object]:
    """OpenEvolve / ShinkaEvolve standard entrypoint."""
    seq = _load_candidate_sequence(program_path)
    feats = PeptideFeaturizer.extract(seq)
    metrics = _EVALUATOR.evaluate(feats, payload=seq)
    metrics["sequence"] = seq
    return metrics
