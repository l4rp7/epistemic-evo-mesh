"""
Modular Dense Embedding Providers for Federated Scientific Delta Mesh.
Aligns paper abstracts (arXiv/bioRxiv/OpenAlex) and candidate sequences
into a shared L2-normalized latent space for the K-Oracle Committee.

Supported backends (auto-selected in priority order):
  1. GeminiEmbeddingProvider  (REST API via GEMINI_API_KEY, zero extra deps)
  2. LocalHFEmbedder          (SciBERT / ESM-2 via transformers + torch if installed)
  3. SpectralNGramEmbedder    (Zero-dep deterministic char/word n-gram random projection)
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import urllib.request
from typing import Protocol, Sequence, Tuple

import numpy as np

USER_AGENT = (
    "Mozilla/5.0 (compatible; Google-Agent; "
    "+https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
)


class EmbeddingProvider(Protocol):
    dim: int

    def embed(self, text: str) -> Tuple[float, ...]:
        ...


def _l2_normalize(vec: np.ndarray) -> Tuple[float, ...]:
    norm = float(np.linalg.norm(vec))
    if norm > 1e-12:
        vec = vec / norm
    return tuple(round(float(v), 6) for v in vec)


class SpectralNGramEmbedder:
    """
    Deterministic signed char/word n-gram random projection (Johnson-Lindenstrauss).
    Preserves lexical and motif cosine similarity offline with zero external dependencies.
    """

    def __init__(self, dim: int = 16) -> None:
        self.dim = dim

    def embed(self, text: str) -> Tuple[float, ...]:
        clean = re.sub(r"\s+", " ", text.lower().strip())
        tokens = re.findall(r"[a-z0-9\-]+", clean)
        # Mix word unigrams + char 3-grams so both abstracts and AA motifs share smooth similarity
        grams = list(tokens)
        compact = re.sub(r"[^a-z0-9]", "", clean)
        for i in range(max(0, len(compact) - 2)):
            grams.append(f"c3:{compact[i:i+3]}")
        if not grams:
            return tuple(0.0 for _ in range(self.dim))

        acc = np.zeros(self.dim, dtype=np.float64)
        for g in grams:
            digest = hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            acc[idx] += sign
        return _l2_normalize(acc)


class GeminiEmbeddingProvider:
    """
    Dense text embeddings via Google Gemini REST API (`gemini-embedding-001`)
    with Matryoshka `outputDimensionality` truncation. Zero external dependencies.
    """

    ENDPOINT = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-embedding-001:embedContent"
    )

    def __init__(self, api_key: str | None = None, dim: int = 16, timeout: int = 15) -> None:
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY is required for GeminiEmbeddingProvider.")
        self.dim = dim
        self.timeout = timeout

    def embed(self, text: str) -> Tuple[float, ...]:
        url = f"{self.ENDPOINT}?key={self.api_key}"
        payload = {
            "content": {"parts": [{"text": text[:4000]}]},
            "outputDimensionality": self.dim,
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "User-Agent": USER_AGENT},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        vals = np.array(data["embedding"]["values"][: self.dim], dtype=np.float64)
        return _l2_normalize(vals)


class LocalHFEmbedder:
    """
    Optional local dense embedder for ESM-2 (`facebook/esm2_t6_8M_UR50D`)
    or SciBERT (`allenai/scibert_scivocab_uncased`) when torch + transformers are installed.
    Projects mean-pooled hidden states via a deterministic orthogonal matrix to `dim`.
    """

    def __init__(
        self,
        model_name: str = "facebook/esm2_t6_8M_UR50D",
        dim: int = 16,
        seed: int = 42,
    ) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.dim = dim
        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()
        hidden = int(self.model.config.hidden_size)
        rng = np.random.default_rng(seed)
        proj = rng.normal(0.0, 1.0 / math.sqrt(hidden), size=(hidden, dim))
        self._proj = proj.astype(np.float32)

    def embed(self, text: str) -> Tuple[float, ...]:
        enc = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        with self._torch.no_grad():
            out = self.model(**enc).last_hidden_state.mean(dim=1).squeeze(0).cpu().numpy()
        return _l2_normalize(out @ self._proj)


def default_embedder(dim: int = 16) -> EmbeddingProvider:
    """Auto-selects GeminiEmbeddingProvider if GEMINI_API_KEY is set, else SpectralNGramEmbedder."""
    if os.environ.get("GEMINI_API_KEY"):
        return GeminiEmbeddingProvider(dim=dim)
    return SpectralNGramEmbedder(dim=dim)


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    return float(np.dot(va, vb) / denom) if denom > 1e-12 else 0.0
