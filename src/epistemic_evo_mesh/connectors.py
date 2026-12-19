"""Live CDC Connectors for bioRxiv, arXiv, and OpenAlex scientific delta feeds."""

from __future__ import annotations

import hashlib
import json
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from typing import List, Tuple

from .core import DeltaRecord, OutcomeStatus
from .embeddings import EmbeddingProvider, default_embedder

USER_AGENT = (
    "Mozilla/5.0 (compatible; Google-Agent; "
    "+https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
)

NULL_KEYWORDS = (
    "null result",
    "negative result",
    "failed to replicate",
    "no significant effect",
    "refuted",
    "contradicts",
    "no detectable activity",
)


def _infer_status_and_score(text: str) -> Tuple[OutcomeStatus, float]:
    low = text.lower()
    if any(k in low for k in NULL_KEYWORDS):
        return "NULL_RESULT", 0.05
    return "CONFIRMED", 0.75


def _text_to_feature_vec(
    text: str,
    dim: int = 6,
    embedder: EmbeddingProvider | None = None,
) -> Tuple[float, ...]:
    """Embeds scientific text via Gemini/ESM-2/SciBERT or SpectralNGram fallback."""
    prov = embedder or default_embedder(dim=dim)
    return prov.embed(text)


def _http_get(url: str, timeout: int = 20) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


class ArxivDeltaConnector:
    """Polls recent arXiv papers via the official Atom API."""

    BASE_URL = "https://export.arxiv.org/api/query"

    def fetch(self, query: str = "cat:q-bio.BM", max_results: int = 5, dim: int = 6) -> List[DeltaRecord]:
        params = urllib.parse.urlencode(
            {
                "search_query": query,
                "sortBy": "submittedDate",
                "sortOrder": "descending",
                "max_results": max_results,
            }
        )
        xml_text = _http_get(f"{self.BASE_URL}?{params}")
        root = ET.fromstring(xml_text)
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        records: List[DeltaRecord] = []
        for entry in root.findall("atom:entry", ns):
            title = (entry.findtext("atom:title", default="", namespaces=ns) or "").strip()
            summary = (entry.findtext("atom:summary", default="", namespaces=ns) or "").strip()
            uri = (entry.findtext("atom:id", default="", namespaces=ns) or "").strip()
            status, score = _infer_status_and_score(f"{title} {summary}")
            records.append(
                DeltaRecord(
                    source="arxiv_api",
                    domain=query,
                    features=_text_to_feature_vec(f"{title} {summary}", dim=dim),
                    outcome_value=score,
                    outcome_status=status,
                    provenance_uri=uri,
                    metadata=(("title", title[:120]),),
                )
            )
        return records


class BiorxivDeltaConnector:
    """Polls recent bioRxiv preprints via the official bioRxiv content API."""

    def fetch(self, days_back: int = 2, max_results: int = 5, dim: int = 6) -> List[DeltaRecord]:
        end = datetime.now(timezone.utc).date()
        start = end - timedelta(days=days_back)
        url = f"https://api.biorxiv.org/details/biorxiv/{start.isoformat()}/{end.isoformat()}/0"
        data = json.loads(_http_get(url))
        records: List[DeltaRecord] = []
        for item in data.get("collection", [])[:max_results]:
            title = item.get("title", "")
            abstract = item.get("abstract", "")
            doi = item.get("doi", "")
            status, score = _infer_status_and_score(f"{title} {abstract}")
            records.append(
                DeltaRecord(
                    source="biorxiv_api",
                    domain=item.get("category", "biology"),
                    features=_text_to_feature_vec(f"{title} {abstract}", dim=dim),
                    outcome_value=score,
                    outcome_status=status,
                    provenance_uri=f"https://doi.org/{doi}" if doi else "biorxiv://unknown",
                    metadata=(("title", title[:120]),),
                )
            )
        return records


class OpenAlexDeltaConnector:
    """Polls recent OpenAlex works with DOI provenance."""

    BASE_URL = "https://api.openalex.org/works"

    def fetch(self, search: str = "protein design", max_results: int = 5, dim: int = 6) -> List[DeltaRecord]:
        params = urllib.parse.urlencode(
            {"search": search, "sort": "publication_date:desc", "per-page": max_results}
        )
        data = json.loads(_http_get(f"{self.BASE_URL}?{params}"))
        records: List[DeltaRecord] = []
        for work in data.get("results", [])[:max_results]:
            title = work.get("title") or ""
            doi = work.get("doi") or work.get("id") or "openalex://unknown"
            status, score = _infer_status_and_score(title)
            records.append(
                DeltaRecord(
                    source="openalex_api",
                    domain=search,
                    features=_text_to_feature_vec(title, dim=dim),
                    outcome_value=score,
                    outcome_status=status,
                    provenance_uri=doi,
                    metadata=(("title", title[:120]),),
                )
            )
        return records
