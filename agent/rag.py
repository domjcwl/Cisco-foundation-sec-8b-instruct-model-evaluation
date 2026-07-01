"""
CVE RAG layer — FAISS vector store over the curated CVE corpus.

Embeddings come from the OpenAI-compatible /v1/embeddings endpoint (your cloud
VM hosting a sentence-transformers model). Index is persisted to disk so it is
built once and reused across runs.

Build:   python -m agent.rag build
Query:   used programmatically by the vuln-cve-intel specialist.
"""
from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .clients import EmbedClient
from .settings import get_settings

try:
    import faiss  # type: ignore
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "faiss-cpu is required for the RAG layer. Install with: pip install faiss-cpu"
    ) from exc


@dataclass
class CVEHit:
    cve_id: str
    title: str
    severity: str
    cvss_v3: float | str
    score: float
    text: str
    maps_to_inventory: list[str]
    tags: list[str]


def _record_to_document(rec: dict) -> str:
    """Flatten a CVE record into a single embeddable / retrievable document."""
    parts = [
        f"{rec.get('id', '')}: {rec.get('title', '')}",
        f"Severity: {rec.get('severity', '')} (CVSSv3 {rec.get('cvss_v3', 'N/A')})",
        f"Affected products: {rec.get('affected_products', '')}",
        f"Affected versions: {', '.join(rec.get('affected_versions', []))}",
        f"Description: {rec.get('description', '')}",
        f"Exploitation: {rec.get('exploitation', '')}",
        f"Detection: {rec.get('detection', '')}",
        f"Remediation: {rec.get('remediation', '')}",
        f"Tags: {', '.join(rec.get('tags', []))}",
    ]
    return "\n".join(p for p in parts if p and not p.endswith(": "))


def _truncate_for_embedding(text: str) -> str:
    """Cap text to the embedder's context window.

    MiniLM-L6-v2 only accepts 256 tokens; long CVE docs overflow it (HTTP 400).
    We truncate the EMBEDDING INPUT only — the full document is still stored in
    metadata and shown to the LLM, so retrieval quality is preserved while the
    embed call stays within bounds. Char-based (no tokenizer dependency)."""
    max_chars = get_settings().rag_embed_max_chars
    if len(text) <= max_chars:
        return text
    return text[:max_chars]


def _normalize(vecs: np.ndarray) -> np.ndarray:
    """L2-normalise so inner product == cosine similarity."""
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vecs / norms


class CVEIndex:
    """Wraps a FAISS inner-product index + parallel metadata list."""

    def __init__(self, index: "faiss.Index", records: list[dict], dim: int):
        self.index = index
        self.records = records
        self.dim = dim

    # -- persistence -----------------------------------------------------
    @staticmethod
    def _paths() -> tuple[Path, Path]:
        s = get_settings()
        d = s.path("faiss_index_dir")
        return d / "cve.faiss", d / "cve_meta.pkl"

    def save(self) -> None:
        idx_path, meta_path = self._paths()
        idx_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(idx_path))
        with open(meta_path, "wb") as fh:
            pickle.dump({"records": self.records, "dim": self.dim}, fh)

    @classmethod
    def load(cls) -> "CVEIndex":
        idx_path, meta_path = cls._paths()
        if not idx_path.exists() or not meta_path.exists():
            raise FileNotFoundError(
                f"FAISS index not found at {idx_path}. Build it first: python -m agent.rag build"
            )
        index = faiss.read_index(str(idx_path))
        with open(meta_path, "rb") as fh:
            meta = pickle.load(fh)
        return cls(index, meta["records"], meta["dim"])

    # -- query -----------------------------------------------------------
    def search(self, query: str, top_k: int | None = None,
               embed_client: EmbedClient | None = None) -> list[CVEHit]:
        s = get_settings()
        k = top_k or s.rag_top_k
        client = embed_client or EmbedClient()
        # Truncate the query the same way as the indexed docs (same embedder limit).
        qvec = np.array(client.embed([_truncate_for_embedding(query)]), dtype="float32")
        qvec = _normalize(qvec)
        scores, idxs = self.index.search(qvec, min(k, len(self.records)))
        hits: list[CVEHit] = []
        for score, i in zip(scores[0], idxs[0]):
            if i < 0:
                continue
            rec = self.records[i]
            hits.append(
                CVEHit(
                    cve_id=rec.get("id", ""),
                    title=rec.get("title", ""),
                    severity=rec.get("severity", ""),
                    cvss_v3=rec.get("cvss_v3", "N/A"),
                    score=float(score),
                    text=_record_to_document(rec),
                    maps_to_inventory=rec.get("maps_to_inventory", []),
                    tags=rec.get("tags", []),
                )
            )
        return hits


def build_index(embed_client: EmbedClient | None = None) -> CVEIndex:
    """Embed the whole CVE corpus and build/persist the FAISS index."""
    s = get_settings()
    client = embed_client or EmbedClient()

    with open(s.path("cve_corpus_file"), "r", encoding="utf-8") as fh:
        corpus = json.load(fh)
    records = corpus["records"]
    # Full documents (stored/displayed) vs. truncated inputs (embedded).
    documents = [_record_to_document(r) for r in records]
    embed_inputs = [_truncate_for_embedding(d) for d in documents]

    # Determine dimension: configured, or auto-probe the endpoint.
    dim = s.embed.dim
    if dim is None:
        dim = client.detect_dim()
        print(f"[rag] auto-detected embedding dimension = {dim}")

    vectors = np.array(client.embed(embed_inputs), dtype="float32")
    if vectors.shape[1] != dim:
        raise ValueError(
            f"Embedding dim mismatch: endpoint returned {vectors.shape[1]}, "
            f"config expects {dim}. Set EMBED_DIM=auto or fix EMBED_DIM/EMBED_MODEL."
        )
    vectors = _normalize(vectors)

    index = faiss.IndexFlatIP(dim)
    index.add(vectors)

    cve_index = CVEIndex(index, records, dim)
    cve_index.save()
    print(f"[rag] built FAISS index with {len(records)} CVE records (dim={dim}).")
    return cve_index


def _cli() -> None:
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "build":
        build_index()
    elif len(sys.argv) > 2 and sys.argv[1] == "query":
        idx = CVEIndex.load()
        for hit in idx.search(" ".join(sys.argv[2:])):
            print(f"\n=== {hit.cve_id} ({hit.severity}, score={hit.score:.3f}) ===")
            print(hit.text[:400])
    else:
        print("usage: python -m agent.rag build | query <text>")


if __name__ == "__main__":
    _cli()
