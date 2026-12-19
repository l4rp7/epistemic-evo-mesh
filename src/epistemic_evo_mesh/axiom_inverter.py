"""
Contradiction-Triggered Axiom Inversion Engine.
When the Federated Scientific Delta Mesh logs a ContradictionEvent (e.g. a
high-scoring surrogate prediction refuted by a NULL_RESULT in wet lab or literature),
this module extracts the violated assumption, negates it, and synthesizes
structurally distinct mutated hypotheses to test the inverted regime.

Supports:
  - Live Gemini LLM (`gemini-2.5-flash` REST API) when GEMINI_API_KEY is set
  - Deterministic mechanistic biophysical inverter as zero-dependency fallback
"""

from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass
from typing import List, Sequence

import numpy as np

from .core import ContradictionEvent
from .peptide_domain import KD_SCALE, PeptideFeaturizer

USER_AGENT = (
    "Mozilla/5.0 (compatible; Google-Agent; "
    "+https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
)

DEFAULT_PEPTIDE_AXIOMS = (
    "Higher average hydrophobicity monotonically increases membrane-binding potency.",
    "Maximizing cationic charge density (> +7) always improves selectivity.",
    "Uniform hydrophobic blocks outperform alternating amphipathic helical motifs.",
)


@dataclass(frozen=True)
class InvertedProposal:
    violated_axiom: str
    inverted_axiom: str
    rationale: str
    mutated_sequences: List[str]
    backend: str


class AxiomInversionEngine:
    """Generates axiom-inverted hypotheses triggered by empirical contradictions."""

    GEMINI_ENDPOINT = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-2.5-flash:generateContent"
    )

    def __init__(
        self,
        axioms: Sequence[str] = DEFAULT_PEPTIDE_AXIOMS,
        api_key: str | None = None,
        seed: int = 42,
    ) -> None:
        self.axioms = tuple(axioms)
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self.rng = np.random.default_rng(seed)

    def invert(
        self,
        contradiction: ContradictionEvent,
        failed_sequence: str,
        n_proposals: int = 4,
    ) -> InvertedProposal:
        if self.api_key:
            try:
                return self._invert_via_gemini(contradiction, failed_sequence, n_proposals)
            except Exception:
                pass
        return self._invert_mechanistic(contradiction, failed_sequence, n_proposals)

    def _invert_via_gemini(
        self,
        contradiction: ContradictionEvent,
        failed_sequence: str,
        n_proposals: int,
    ) -> InvertedProposal:
        prompt = (
            "A scientific surrogate predicted a high score "
            f"({contradiction.prior_prediction:.3f}) for peptide sequence `{failed_sequence}`, "
            f"but empirical ground truth returned {contradiction.outcome_status} "
            f"({contradiction.outcome_value:.3f}, source: {contradiction.provenance_uri}).\n"
            f"Current domain axioms:\n"
            + "\n".join(f"- {a}" for a in self.axioms)
            + "\nIdentify the violated axiom, write its exact negation, and propose "
            f"{n_proposals} valid 16-residue amino acid sequences (20 standard AA letters only) "
            "that test the inverted axiom.\n"
            'Return strict JSON: {"violated_axiom": str, "inverted_axiom": str, '
            '"rationale": str, "mutated_sequences": [str, ...]}.'
        )
        url = f"{self.GEMINI_ENDPOINT}?key={self.api_key}"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.7},
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "User-Agent": USER_AGENT},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        text = raw["candidates"][0]["content"]["parts"][0]["text"]
        parsed = json.loads(text)
        seqs = [s.strip().upper() for s in parsed.get("mutated_sequences", []) if s.strip()]
        if not seqs:
            raise ValueError("Empty sequences from LLM")
        return InvertedProposal(
            violated_axiom=str(parsed.get("violated_axiom", self.axioms[0])),
            inverted_axiom=str(parsed.get("inverted_axiom", "")),
            rationale=str(parsed.get("rationale", "")),
            mutated_sequences=seqs[:n_proposals],
            backend="gemini-2.5-flash",
        )

    def _invert_mechanistic(
        self,
        contradiction: ContradictionEvent,
        failed_sequence: str,
        n_proposals: int,
    ) -> InvertedProposal:
        """
        Zero-dependency mechanistic inverter: diagnoses biophysical failure mode
        from the failed sequence's descriptors and applies targeted helical-wheel inversion.
        """
        seq = failed_sequence.upper().strip()
        mean_h = sum(KD_SCALE.get(aa, 0.0) for aa in seq) / max(1, len(seq))
        feats = PeptideFeaturizer.extract(seq)
        net_charge_norm = feats[2]

        if mean_h > 1.1:
            violated = self.axioms[0]
            inverted = (
                "Excessive hydrophobicity (> 1.35 KD) triggers hemolytic aggregation; "
                "balance amphipathic polarity by placing K/R every 3–4 residues on the polar face."
            )
            rationale = (
                f"Failed sequence had mean KD={mean_h:.2f} (error={contradiction.delta_error:.2f}); "
                "inverting hydropathy via 3.6-residue alpha-helix amphipathic substitution."
            )
            # Construct true 3.6-residue alpha-helix amphipathic face (polar at i % 7 in {0, 3, 4})
            cationic_pool = ["K", "R", "K"]
            polar_pool = ["Q", "S", "N", "T"]
            hydro_pool = ["L", "F", "A", "W", "I"]
            mutated: List[str] = []
            for _ in range(n_proposals):
                chars = list(seq)
                for i in range(len(chars)):
                    slot = i % 7
                    if slot in (0, 3):
                        chars[i] = cationic_pool[int(self.rng.integers(0, len(cationic_pool)))]
                    elif slot == 4:
                        chars[i] = polar_pool[int(self.rng.integers(0, len(polar_pool)))]
                    elif KD_SCALE.get(chars[i], 0.0) > 3.5:
                        chars[i] = hydro_pool[int(self.rng.integers(0, len(hydro_pool)))]
                mutated.append("".join(chars))
        elif net_charge_norm > 0.9:
            violated = self.axioms[1]
            inverted = "Moderate cationic charge (+3 to +6) paired with hydrophobic anchor residues beats extreme charge."
            rationale = f"Excess charge density detected (norm={net_charge_norm:.2f}); balancing with L/A/F."
            mutated = []
            for _ in range(n_proposals):
                chars = list(seq)
                for i in range(0, len(chars), 2):
                    if chars[i] in ("K", "R"):
                        chars[i] = ["L", "A", "F", "I"][int(self.rng.integers(0, 4))]
                mutated.append("".join(chars))
        else:
            violated = self.axioms[2]
            inverted = "Periodic 3.6-residue amphipathic spacing maximizes helical hydrophobic moment mu_H."
            rationale = "Restructuring sequence onto an alternating cationic/hydrophobic alpha-helix template."
            templates = ["KLLKLLKKLLKLLKKA", "RLLKLLKRLLKLLKKA", "KFLKLLKKFLKLLKKA", "KLLKWLKKLLKLLKRA"]
            mutated = templates[:n_proposals]

        return InvertedProposal(
            violated_axiom=violated,
            inverted_axiom=inverted,
            rationale=rationale,
            mutated_sequences=mutated,
            backend="mechanistic-inverter",
        )
