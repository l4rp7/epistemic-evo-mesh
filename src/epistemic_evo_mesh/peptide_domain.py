"""
Real Biophysical Testbed: De Novo Amphipathic Peptide Sequence Optimization.
Uses standard Kyte-Doolittle hydropathy, Eisenberg alpha-helix hydrophobic moment
(100 deg/residue), pH 7.4 net charge, aromatic fraction, and Boman binding proxy.
Includes a realistic hemolytic/aggregation trap that fools naive single surrogates.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"

KD_SCALE = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5, "M": 1.9, "A": 1.8,
    "G": -0.4, "T": -0.7, "S": -0.8, "W": -0.9, "Y": -1.3, "P": -1.6,
    "H": -3.2, "E": -3.5, "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}

CHARGE_PH74 = {"K": 1.0, "R": 1.0, "H": 0.1, "D": -1.0, "E": -1.0}

BOMAN_SCALE = {
    "L": -4.92, "I": -4.92, "V": -4.04, "F": -2.98, "M": -2.35, "W": -2.33,
    "A": -1.81, "C": -1.28, "G": -0.94, "Y": 0.14, "T": 2.57, "S": 3.40,
    "H": 4.66, "Q": 5.54, "K": 5.55, "N": 6.64, "E": 6.81, "D": 8.72,
    "R": 14.92, "P": 0.0,
}


class PeptideFeaturizer:
    """Extracts a normalized 6D biophysical descriptor vector from any AA sequence."""

    DIM = 6

    @staticmethod
    def extract(seq: str) -> Tuple[float, ...]:
        seq = seq.upper().strip()
        n = max(1, len(seq))
        h_vals = [KD_SCALE.get(aa, 0.0) for aa in seq]
        mean_h = sum(h_vals) / n

        angle_rad = math.radians(100.0)
        sum_sin = sum(h * math.sin(i * angle_rad) for i, h in enumerate(h_vals))
        sum_cos = sum(h * math.cos(i * angle_rad) for i, h in enumerate(h_vals))
        mu_h = math.sqrt(sum_sin ** 2 + sum_cos ** 2) / n

        net_charge = sum(CHARGE_PH74.get(aa, 0.0) for aa in seq) / n
        aromatic_frac = sum(1 for aa in seq if aa in "FWY") / n
        proline_gly_frac = sum(1 for aa in seq if aa in "PG") / n
        boman = (sum(BOMAN_SCALE.get(aa, 0.0) for aa in seq) / n) / 5.0

        return (
            round(mean_h / 2.5, 5),
            round(mu_h / 2.5, 5),
            round(net_charge * 2.5, 5),
            round((aromatic_frac - 0.15) * 3.0, 5),
            round((proline_gly_frac - 0.10) * 3.0, 5),
            round(boman, 5),
        )


def biophysical_ground_truth(seq: str) -> float:
    """
    Realistic non-linear wet-lab therapeutic index oracle in [0, 1].
    Rewards amphipathic helical moment (mu_H ~ 2.3), cationic charge (+4.5),
    and balanced hydropathy (~0.15). Penalizes hemolytic aggregation (mean KD > 1.35)
    and helix breakers (P/G).
    """
    seq = seq.upper().strip()
    n = max(1, len(seq))
    h_vals = [KD_SCALE.get(aa, 0.0) for aa in seq]
    mean_h = sum(h_vals) / n

    angle_rad = math.radians(100.0)
    mu_h = math.sqrt(
        sum(h * math.sin(i * angle_rad) for i, h in enumerate(h_vals)) ** 2
        + sum(h * math.cos(i * angle_rad) for i, h in enumerate(h_vals)) ** 2
    ) / n

    total_charge = sum(CHARGE_PH74.get(aa, 0.0) for aa in seq)
    pg_count = sum(1 for aa in seq if aa in "PG")
    cys_count = seq.count("C")

    r_amph = math.exp(-((mu_h - 2.3) ** 2) / 1.1)
    r_charge = math.exp(-((total_charge - 4.5) ** 2) / 7.5)
    r_hydro = math.exp(-((mean_h - 0.15) ** 2) / 1.0)

    hemolysis_penalty = 0.15 if mean_h > 1.35 else 1.0
    helix_penalty = math.exp(-0.40 * pg_count) * (0.75 if cys_count > 1 else 1.0)

    return float(max(0.0, min(1.0, r_amph * r_charge * r_hydro * hemolysis_penalty * helix_penalty)))


def mutate_peptide(seq: str, rng: np.random.Generator, n_muts: int = 2) -> str:
    chars = list(seq)
    for _ in range(n_muts):
        idx = int(rng.integers(0, len(chars)))
        chars[idx] = AMINO_ACIDS[int(rng.integers(0, len(AMINO_ACIDS)))]
    return "".join(chars)


def random_peptide(length: int, rng: np.random.Generator) -> str:
    return "".join(AMINO_ACIDS[int(rng.integers(0, len(AMINO_ACIDS)))] for _ in range(length))


def run_cli() -> None:
    sample = "KLLKLLKKLLKLLKKL"
    print("Sample peptide:", sample)
    print("6D features:", PeptideFeaturizer.extract(sample))
    print("Ground-truth therapeutic index:", round(biophysical_ground_truth(sample), 4))
