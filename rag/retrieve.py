"""Hybrid retrieval: dense + BM25 -> reciprocal rank fusion -> cross-encoder rerank."""
import json
import re

from fastembed import SparseTextEmbedding, TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from qdrant_client import QdrantClient, models

from . import config
from .ingest import embed_input

PARA_REF_RE = re.compile(r"\b(?:para(?:graph)?s?\.?\s*)(\d{1,2}(?:\.\d{1,3}){1,3})", re.I)


class Retriever:
    def __init__(self):
        if not config.CHUNKS_FILE.exists():
            raise SystemExit("No index found. Run:  python -m rag ingest")
        with config.CHUNKS_FILE.open(encoding="utf-8") as f:
            self.chunks = {c["id"]: c for c in map(json.loads, f)}
        self.abbrev = json.loads(config.ABBREV_FILE.read_text(encoding="utf-8"))
        self.client = QdrantClient(path=str(config.QDRANT_DIR))
        self.dense = TextEmbedding(config.DENSE_MODEL, cache_dir=config.MODEL_CACHE)
        self.sparse = SparseTextEmbedding(config.SPARSE_MODEL, cache_dir=config.MODEL_CACHE)
        self.reranker = TextCrossEncoder(config.RERANK_MODEL, cache_dir=config.MODEL_CACHE)

    def expand(self, question):
        """Append the long form of any acronym from the manual's own abbreviation list."""
        extra = [self.abbrev[t] for t in re.findall(r"[A-Za-z][A-Za-z&\-]+", question) if t in self.abbrev]
        return f"{question} ({'; '.join(extra)})" if extra else question

    def search(self, question, k=config.TOP_K, mode="hybrid_rerank"):
        """mode: dense | bm25 | hybrid | hybrid_rerank. Returns [(chunk, score)]."""
        query = self.expand(question)
        dense = next(iter(self.dense.query_embed(query))).tolist()
        sv = next(iter(self.sparse.query_embed(query)))
        sparse = models.SparseVector(indices=sv.indices.tolist(), values=sv.values.tolist())
        name = config.COLLECTION

        if mode in ("dense", "bm25"):
            vector, using = (dense, "dense") if mode == "dense" else (sparse, "bm25")
            points = self.client.query_points(name, query=vector, using=using, limit=k).points
        else:
            points = self.client.query_points(
                name,
                prefetch=[models.Prefetch(query=dense, using="dense", limit=config.CANDIDATES),
                          models.Prefetch(query=sparse, using="bm25", limit=config.CANDIDATES)],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=config.RERANK_POOL if mode == "hybrid_rerank" else k,
            ).points
        hits = [(self.chunks[p.id], p.score) for p in points]

        if mode == "hybrid_rerank":
            scores = self.reranker.rerank(query, [embed_input(c) for c, _ in hits])
            hits = sorted(zip((c for c, _ in hits), scores), key=lambda h: -h[1])[:k]
            hits = self.pin_references(question, hits, k)
        return hits

    def pin_references(self, question, hits, k):
        """If the user names a paragraph ('para 6.11.6'), fetch it directly."""
        refs = PARA_REF_RE.findall(question)
        if not refs:
            return hits
        pinned = [(c, 100.0) for c in self.chunks.values()
                  if any(p == r or p.startswith(r + ".") for r in refs for p in c["paras"])][:k]
        ids = {c["id"] for c, _ in pinned}
        return (pinned + [h for h in hits if h[0]["id"] not in ids])[:k]
