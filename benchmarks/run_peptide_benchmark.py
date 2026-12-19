"""
Paired A/B Benchmark:
  Arm A (Naive Single-Oracle Evolution: greedy mu selection, no disagreement awareness)
    vs.
  Arm B (Epistemic Dual-Track + Federated Delta Mesh: K=5 RPN + MAP-Elites + NULL upweighting)

Both arms receive the EXACT same initial public seed data and the EXACT same
wet-lab falsification budget (8 generations x 4 lab tests = 32 wet-lab calls).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from epistemic_evo_mesh.core import (
    DeltaRecord,
    EpistemicEvaluator,
    EpistemicOracleCommittee,
    FederatedDeltaMesh,
    MAPElitesArchive,
)
from epistemic_evo_mesh.peptide_domain import (
    PeptideFeaturizer,
    biophysical_ground_truth,
    mutate_peptide,
    random_peptide,
)


def make_seed_dataset(rng: np.random.Generator, n_seed: int = 24) -> List[Tuple[str, float]]:
    """Public seed library: random peptides + a few weak cationic starters."""
    rows: List[Tuple[str, float]] = []
    for _ in range(n_seed - 4):
        seq = random_peptide(16, rng)
        rows.append((seq, biophysical_ground_truth(seq)))
    # 4 weak cationic/hydrophobic starters (far from optimal amphipathic helix)
    for starter in ("KAAKAAKAAKAAKAAK", "LALALALALALALALA", "KKDDDDKKDDDDKKDD", "GKLGKLGKLGKLGKLG"):
        rows.append((starter, biophysical_ground_truth(starter)))
    return rows


def run_single_seed(seed: int, gens: int = 8, pop_size: int = 80, lab_budget: int = 4) -> Tuple[float, float, int]:
    rng_seed = np.random.default_rng(seed)
    seed_rows = make_seed_dataset(rng_seed, n_seed=24)

    # --- Arm A: Naive Single-Oracle Evolution (greedy mu, no epistemic disagreement) ---
    rng_a = np.random.default_rng(seed + 100)
    mesh_a = FederatedDeltaMesh()
    naive_oracle = EpistemicOracleCommittee(
        in_dim=PeptideFeaturizer.DIM, num_oracles=1, beta_safe=0.0, gamma_explore=0.0, seed=seed
    )
    for seq, y in seed_rows:
        mesh_a.ingest(
            DeltaRecord("seed", "peptide", PeptideFeaturizer.extract(seq), y, "CONFIRMED" if y > 0.35 else "NULL_RESULT", "doi:seed")
        )
    naive_oracle.recalibrate(mesh_a.pull_recalibration_batch(), steps=120, null_weight=1.0)
    pool_a = list(seed_rows)
    best_true_a = max(y for _, y in seed_rows)

    for g in range(gens):
        # Mutate from top-8 observed peptides in pool_a
        top_parents = [s for s, _ in sorted(pool_a, key=lambda r: r[1], reverse=True)[:8]]
        cands = [
            mutate_peptide(top_parents[int(rng_a.integers(0, len(top_parents)))], rng_a, n_muts=2)
            if rng_a.random() < 0.8 else random_peptide(16, rng_a)
            for _ in range(pop_size)
        ]
        feats = np.array([PeptideFeaturizer.extract(s) for s in cands], dtype=np.float32)
        mu = naive_oracle.score_candidates(feats)["mu"]
        top_idx = np.argsort(mu)[::-1][:lab_budget]
        for idx in top_idx:
            seq = cands[int(idx)]
            y = biophysical_ground_truth(seq)
            best_true_a = max(best_true_a, y)
            pool_a.append((seq, y))
            mesh_a.ingest(
                DeltaRecord("lab", "peptide", tuple(feats[int(idx)]), y, "CONFIRMED" if y > 0.35 else "NULL_RESULT", f"lab://a/{g}")
            )
        naive_oracle.recalibrate(mesh_a.pull_recalibration_batch(), steps=80, null_weight=1.0)

    # --- Arm B: Epistemic Dual-Track + Federated Delta Mesh (K=5 RPN + MAP-Elites) ---
    rng_b = np.random.default_rng(seed + 100)
    mesh_b = FederatedDeltaMesh()
    committee = EpistemicOracleCommittee(
        in_dim=PeptideFeaturizer.DIM, num_oracles=5, beta_safe=0.5, gamma_explore=1.0, seed=seed
    )
    archive = MAPElitesArchive(grid_bins=8, bounds=(-1.5, 1.5))
    evaluator = EpistemicEvaluator(committee, mesh_b, archive, mu_threshold=0.25, sigma_threshold=0.06)
    for seq, y in seed_rows:
        f = PeptideFeaturizer.extract(seq)
        archive.add_verified(f, y, payload=seq)
        mesh_b.ingest(
            DeltaRecord("seed", "peptide", f, y, "CONFIRMED" if y > 0.35 else "NULL_RESULT", "doi:seed")
        )
    committee.recalibrate(mesh_b.pull_recalibration_batch(), steps=120, null_weight=1.75)
    best_true_b = max(y for _, y in seed_rows)

    for g in range(gens):
        # Cosine-annealed exploration: high sigma_ep exploration early -> exploitation late
        committee.set_annealed_gamma(step=g, total_steps=gens, gamma_max=1.0, gamma_min=0.0)
        elites = sorted(archive.cells.values(), key=lambda c: c.j_safe, reverse=True)[:8]
        parent_seqs = [c.payload for c in elites if c.payload]
        cands = [
            mutate_peptide(parent_seqs[int(rng_b.integers(0, len(parent_seqs)))], rng_b, n_muts=2)
            if (parent_seqs and rng_b.random() < 0.8) else random_peptide(16, rng_b)
            for _ in range(pop_size)
        ]
        feats_all = np.array([PeptideFeaturizer.extract(s) for s in cands], dtype=np.float32)
        scores_all = committee.score_candidates(feats_all)
        for idx in np.argsort(scores_all["j_lab"])[::-1][:lab_budget]:
            s = cands[int(idx)]
            f = tuple(feats_all[int(idx)])
            y = biophysical_ground_truth(s)
            best_true_b = max(best_true_b, y)
            archive.add_verified(f, y, payload=s)
            mesh_b.ingest(
                DeltaRecord("wet_lab", "peptide", f, y, "CONFIRMED" if y > 0.35 else "NULL_RESULT", f"lab://b/{g}"),
                prior_prediction=float(scores_all["mu"][int(idx)]),
            )

        committee.recalibrate(mesh_b.pull_recalibration_batch(), steps=80, null_weight=1.75)
        archive.rescore(committee)

    return best_true_a, best_true_b, mesh_b.contradictions_logged


def main() -> None:
    seeds = [11, 22, 33, 44, 55]
    naive_scores, epi_scores, contradictions = [], [], []
    print("=== Paired Peptide Discovery Benchmark (5 seeds, 32 wet-lab calls/arm) ===")
    for s in seeds:
        a, b, c = run_single_seed(s)
        naive_scores.append(a)
        epi_scores.append(b)
        contradictions.append(c)
        print(f"Seed {s} | Naive Single-Oracle={a:.4f} | Epistemic+DeltaMesh={b:.4f} | Delta={b - a:+.4f} | Contradictions={c}")
    print("-" * 74)
    print(
        f"MEAN   | Naive={np.mean(naive_scores):.4f} +- {np.std(naive_scores):.4f} | "
        f"Epistemic={np.mean(epi_scores):.4f} +- {np.std(epi_scores):.4f} | "
        f"Avg Gain={np.mean(epi_scores) - np.mean(naive_scores):+.4f} | "
        f"Wins={sum(b > a for a, b in zip(naive_scores, epi_scores))}/{len(seeds)}"
    )


if __name__ == "__main__":
    main()
