"""Core Epistemic Oracle Committee, MAP-Elites Archive, and Federated Delta Mesh."""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except Exception:
    HAS_TORCH = False

OutcomeStatus = Literal["CONFIRMED", "NULL_RESULT", "REFUTED"]
Regime = Literal["CONSENSUS_WINNER", "FRONTIER_FALSIFY", "BLIND_SPOT", "CONSENSUS_TRASH"]


@dataclass(frozen=True)
class DeltaRecord:
    """Normalized scientific observation emitted by any federated connector."""
    source: str
    domain: str
    features: Tuple[float, ...]
    outcome_value: float
    outcome_status: OutcomeStatus
    provenance_uri: str
    metadata: Tuple[Tuple[str, str], ...] = ()
    timestamp: float = field(default_factory=time.time)

    @property
    def hypothesis_hash(self) -> str:
        payload = f"{self.domain}:{tuple(round(v, 5) for v in self.features)}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class ContradictionEvent:
    hypothesis_hash: str
    prior_prediction: float
    outcome_value: float
    delta_error: float
    outcome_status: OutcomeStatus
    provenance_uri: str
    timestamp: float


class FederatedDeltaMesh:
    """
    Zero-copy event bus and deduplicated store for live scientific deltas.
    Tracks contradictions where empirical NULL/REFUTED records refute surrogates.
    """

    def __init__(self) -> None:
        self._records: Dict[str, DeltaRecord] = {}
        self._unconsumed_hashes: List[str] = []
        self.contradictions: List[ContradictionEvent] = []

    @property
    def contradictions_logged(self) -> int:
        return len(self.contradictions)

    def ingest(
        self,
        record: DeltaRecord,
        prior_prediction: Optional[float] = None,
        contradiction_threshold: float = 0.25,
    ) -> bool:
        h = record.hypothesis_hash
        is_new = h not in self._records
        self._records[h] = record
        if is_new:
            self._unconsumed_hashes.append(h)

        if prior_prediction is not None:
            err = abs(prior_prediction - record.outcome_value)
            if err >= contradiction_threshold:
                self.contradictions.append(
                    ContradictionEvent(
                        hypothesis_hash=h,
                        prior_prediction=prior_prediction,
                        outcome_value=record.outcome_value,
                        delta_error=err,
                        outcome_status=record.outcome_status,
                        provenance_uri=record.provenance_uri,
                        timestamp=record.timestamp,
                    )
                )
        return is_new

    def pull_recalibration_batch(self, max_items: int = 256) -> List[DeltaRecord]:
        if not self._records:
            return []
        fresh = [self._records[h] for h in self._unconsumed_hashes[:max_items]]
        self._unconsumed_hashes = self._unconsumed_hashes[max_items:]
        if len(fresh) < max_items:
            seen = {r.hypothesis_hash for r in fresh}
            existing = [r for h, r in self._records.items() if h not in seen]
            fresh.extend(existing[: max_items - len(fresh)])
        return fresh

    def all_records(self) -> List[DeltaRecord]:
        return list(self._records.values())

    def __len__(self) -> int:
        return len(self._records)


class _NumpyPriorMLP:
    """2-layer tanh MLP + frozen randomized prior network in pure NumPy."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        rng: np.random.Generator,
        lr: float,
        prior_scale: float = 0.55,
    ) -> None:
        self.lr = lr
        self.prior_scale = prior_scale

        def init_w(scale: float = 1.0):
            s1 = scale * math.sqrt(2.0 / (in_dim + hidden_dim))
            s2 = scale * math.sqrt(2.0 / (hidden_dim + hidden_dim))
            s3 = scale * math.sqrt(2.0 / (hidden_dim + 1))
            return (
                rng.normal(0, s1, (in_dim, hidden_dim)),
                rng.normal(0, 0.2 * scale, hidden_dim),
                rng.normal(0, s2, (hidden_dim, hidden_dim)),
                rng.normal(0, 0.2 * scale, hidden_dim),
                rng.normal(0, s3, (hidden_dim, 1)),
                np.zeros(1),
            )

        self.W1, self.b1, self.W2, self.b2, self.W3, self.b3 = init_w(1.0)
        self.pW1, self.pb1, self.pW2, self.pb2, self.pW3, self.pb3 = init_w(1.4)

    def _prior(self, x: np.ndarray) -> np.ndarray:
        h1 = np.tanh(x @ self.pW1 + self.pb1)
        h2 = np.tanh(h1 @ self.pW2 + self.pb2)
        return self.prior_scale * (h2 @ self.pW3 + self.pb3).squeeze(-1)

    def predict(self, x: np.ndarray) -> np.ndarray:
        h1 = np.tanh(x @ self.W1 + self.b1)
        h2 = np.tanh(h1 @ self.W2 + self.b2)
        return (h2 @ self.W3 + self.b3).squeeze(-1) + self._prior(x)

    def fit_steps(self, x: np.ndarray, y: np.ndarray, w: np.ndarray, steps: int) -> float:
        n = len(x)
        prior_y = self._prior(x)
        loss = 0.0
        for _ in range(steps):
            h1 = np.tanh(x @ self.W1 + self.b1)
            h2 = np.tanh(h1 @ self.W2 + self.b2)
            pred = (h2 @ self.W3 + self.b3).squeeze(-1) + prior_y
            err = pred - y
            loss = float(np.mean(w * err * err))

            d_pred = (2.0 / n) * (w * err)[:, None]
            dW3 = h2.T @ d_pred + 1e-4 * self.W3
            db3 = d_pred.sum(axis=0)
            dh2 = (d_pred @ self.W3.T) * (1.0 - h2 * h2)
            dW2 = h1.T @ dh2 + 1e-4 * self.W2
            db2 = dh2.sum(axis=0)
            dh1 = (dh2 @ self.W2.T) * (1.0 - h1 * h1)
            dW1 = x.T @ dh1 + 1e-4 * self.W1
            db1 = dh1.sum(axis=0)

            self.W3 -= self.lr * dW3
            self.b3 -= self.lr * db3
            self.W2 -= self.lr * dW2
            self.b2 -= self.lr * db2
            self.W1 -= self.lr * dW1
            self.b1 -= self.lr * db1
        return loss


if HAS_TORCH:
    class _TorchPriorMLP(nn.Module):
        def __init__(self, in_dim: int, hidden_dim: int, prior_scale: float = 0.55) -> None:
            super().__init__()
            self.prior_scale = prior_scale
            self.trainable = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.Tanh(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.Tanh(),
                nn.Linear(hidden_dim, 1),
            )
            self.prior = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.Tanh(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.Tanh(),
                nn.Linear(hidden_dim, 1),
            )
            for p in self.prior.parameters():
                p.requires_grad_(False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return (self.trainable(x) + self.prior_scale * self.prior(x)).squeeze(-1)


class EpistemicOracleCommittee:
    """K-Oracle ensemble with Randomized Prior Networks for calibrated OOD sigma_ep."""

    def __init__(
        self,
        in_dim: int,
        num_oracles: int = 5,
        hidden_dim: int = 48,
        beta_safe: float = 1.5,
        gamma_explore: float = 2.0,
        lr: float = 2.5e-2,
        seed: int = 42,
    ) -> None:
        self.in_dim = in_dim
        self.num_oracles = num_oracles
        self.beta_safe = beta_safe
        self.gamma_explore = gamma_explore
        self.rng = np.random.default_rng(seed)
        self.backend = "pytorch" if HAS_TORCH else "numpy"

        if HAS_TORCH:
            torch.manual_seed(seed)
            self.oracles = nn.ModuleList(
                [_TorchPriorMLP(in_dim, hidden_dim) for _ in range(num_oracles)]
            )
            self.optimizers = [
                torch.optim.AdamW(m.trainable.parameters(), lr=lr, weight_decay=1e-4)
                for m in self.oracles
            ]
        else:
            self.oracles = [
                _NumpyPriorMLP(in_dim, hidden_dim, np.random.default_rng(seed + i), lr)
                for i in range(num_oracles)
            ]

    def predict(self, x_np: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if HAS_TORCH:
            with torch.no_grad():
                xt = torch.tensor(x_np, dtype=torch.float32)
                preds = torch.stack([m(xt) for m in self.oracles], dim=0).numpy()
        else:
            preds = np.stack([m.predict(x_np) for m in self.oracles], axis=0)
        return preds.mean(axis=0), preds.std(axis=0)

    def set_annealed_gamma(
        self,
        step: int,
        total_steps: int,
        gamma_max: float = 1.0,
        gamma_min: float = 0.0,
    ) -> float:
        """Cosine-anneal exploration weight gamma_explore from gamma_max -> gamma_min."""
        denom = max(1, total_steps - 1)
        cos_w = 0.5 * (1.0 + math.cos(math.pi * min(step, denom) / denom))
        self.gamma_explore = gamma_min + (gamma_max - gamma_min) * cos_w
        return self.gamma_explore

    def score_candidates(self, x_np: np.ndarray) -> Dict[str, np.ndarray]:
        mu, sigma_ep = self.predict(x_np)
        return {
            "mu": mu,
            "sigma_ep": sigma_ep,
            "j_safe": mu - self.beta_safe * sigma_ep,
            "j_lab": mu + self.gamma_explore * sigma_ep,
        }

    def recalibrate(
        self,
        records: List[DeltaRecord],
        steps: int = 100,
        null_weight: float = 1.75,
    ) -> float:
        if not records:
            return 0.0
        x_all = np.array([r.features for r in records], dtype=np.float32)
        y_all = np.array([r.outcome_value for r in records], dtype=np.float32)
        w_all = np.array(
            [null_weight if r.outcome_status in ("NULL_RESULT", "REFUTED") else 1.0 for r in records],
            dtype=np.float32,
        )
        n = len(records)
        total_loss = 0.0
        for i in range(self.num_oracles):
            idx = self.rng.integers(0, n, size=n)
            xb, yb, wb = x_all[idx], y_all[idx], w_all[idx]
            if HAS_TORCH:
                m, opt = self.oracles[i], self.optimizers[i]
                m.train()
                xt, yt, wt = torch.tensor(xb), torch.tensor(yb), torch.tensor(wb)
                for _ in range(steps):
                    opt.zero_grad()
                    loss = (wt * (m(xt) - yt).pow(2)).mean()
                    loss.backward()
                    opt.step()
                total_loss += float(loss.item())
            else:
                total_loss += self.oracles[i].fit_steps(xb, yb, wb, steps)
        return total_loss / self.num_oracles


@dataclass
class Candidate:
    features: Tuple[float, ...]
    descriptor: Tuple[int, int]
    j_safe: float
    j_lab: float
    mu: float
    sigma_ep: float
    regime: Regime
    payload: Optional[str] = None
    verified: bool = False


class MAPElitesArchive:
    """Quality-Diversity archive indexed by 2D behavioral niche."""

    def __init__(self, grid_bins: int = 8, bounds: Tuple[float, float] = (-2.0, 2.0)) -> None:
        self.grid_bins = grid_bins
        self.lo, self.hi = bounds
        self.cells: Dict[Tuple[int, int], Candidate] = {}

    def niche(self, features: Tuple[float, ...]) -> Tuple[int, int]:
        span = max(1e-6, self.hi - self.lo)
        b0 = max(0, min(self.grid_bins - 1, int((features[0] - self.lo) / span * self.grid_bins)))
        b1 = max(0, min(self.grid_bins - 1, int((features[1] - self.lo) / span * self.grid_bins)))
        return (b0, b1)

    def try_add(self, cand: Candidate) -> bool:
        prev = self.cells.get(cand.descriptor)
        if prev is None or cand.j_safe > prev.j_safe:
            self.cells[cand.descriptor] = cand
            return True
        return False

    def add_verified(self, features: Tuple[float, ...], y_true: float, payload: Optional[str] = None) -> bool:
        """Insert a ground-truth wet-lab observation directly into its MAP-Elites niche."""
        cand = Candidate(
            features=features,
            descriptor=self.niche(features),
            j_safe=y_true,
            j_lab=y_true,
            mu=y_true,
            sigma_ep=0.0,
            regime="CONSENSUS_WINNER",
            payload=payload,
            verified=True,
        )
        return self.try_add(cand)

    def rescore(self, committee: EpistemicOracleCommittee) -> None:
        if not self.cells:
            return
        unverified_keys = [k for k, c in self.cells.items() if not c.verified]
        if not unverified_keys:
            return
        feats = np.array([self.cells[k].features for k in unverified_keys], dtype=np.float32)
        scores = committee.score_candidates(feats)
        for i, k in enumerate(unverified_keys):
            c = self.cells[k]
            self.cells[k] = Candidate(
                features=c.features,
                descriptor=c.descriptor,
                j_safe=float(scores["j_safe"][i]),
                j_lab=float(scores["j_lab"][i]),
                mu=float(scores["mu"][i]),
                sigma_ep=float(scores["sigma_ep"][i]),
                regime=c.regime,
                payload=c.payload,
                verified=False,
            )

    def best_safe(self) -> Optional[Candidate]:
        return max(self.cells.values(), key=lambda c: c.j_safe) if self.cells else None


class EpistemicEvaluator:
    """Drop-in evaluator adapter for OpenEvolve / ShinkaEvolve."""

    def __init__(
        self,
        committee: EpistemicOracleCommittee,
        mesh: FederatedDeltaMesh,
        archive: MAPElitesArchive,
        mu_threshold: float = 0.45,
        sigma_threshold: float = 0.14,
    ) -> None:
        self.committee = committee
        self.mesh = mesh
        self.archive = archive
        self.mu_threshold = mu_threshold
        self.sigma_threshold = sigma_threshold
        self.falsification_queue: List[Candidate] = []

    def classify(self, mu: float, sigma_ep: float) -> Regime:
        high_mu = mu >= self.mu_threshold
        high_sig = sigma_ep >= self.sigma_threshold
        if high_mu and not high_sig:
            return "CONSENSUS_WINNER"
        if high_mu and high_sig:
            return "FRONTIER_FALSIFY"
        if not high_mu and high_sig:
            return "BLIND_SPOT"
        return "CONSENSUS_TRASH"

    def evaluate(
        self,
        features: Tuple[float, ...],
        payload: Optional[str] = None,
    ) -> Dict[str, object]:
        scores = self.committee.score_candidates(np.array([features], dtype=np.float32))
        mu = float(scores["mu"][0])
        sigma_ep = float(scores["sigma_ep"][0])
        j_safe = float(scores["j_safe"][0])
        j_lab = float(scores["j_lab"][0])
        regime = self.classify(mu, sigma_ep)

        cand = Candidate(
            features=features,
            descriptor=self.archive.niche(features),
            j_safe=j_safe,
            j_lab=j_lab,
            mu=mu,
            sigma_ep=sigma_ep,
            regime=regime,
            payload=payload,
        )

        if regime == "CONSENSUS_WINNER":
            self.archive.try_add(cand)
        elif regime in ("FRONTIER_FALSIFY", "BLIND_SPOT"):
            self.falsification_queue.append(cand)
            if regime == "BLIND_SPOT":
                self.archive.try_add(cand)

        return {
            "combined_score": j_safe,
            "mu": mu,
            "sigma_ep": sigma_ep,
            "j_lab": j_lab,
            "regime": regime,
        }

    def pop_top_falsifications(self, budget: int = 4) -> List[Candidate]:
        self.falsification_queue.sort(key=lambda c: c.j_lab, reverse=True)
        selected = self.falsification_queue[:budget]
        self.falsification_queue = self.falsification_queue[budget:]
        return selected
