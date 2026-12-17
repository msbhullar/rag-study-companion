# rag/hybrid.py
# Hybrid search and re-ranking on top of a chunk store.
#
#   query ──► vector search (top fetch_k) ──┐
#         └─► BM25 keyword search (top fetch_k) ─┴─► reciprocal rank fusion ──► cross-encoder re-rank ──► top k
#
# RetrievalStore wraps any store with the search(query, k) / get_by_ids(ids) interface
# (PgChunkStore, MemoryChunkStore), so every retrieval strategy (basic, sentence_window,
# auto_merging) and the corrective-RAG graph get hybrid search and re-ranking without changes:
# sentence_window still expands the (now better ranked) hits with their neighbours.
#
# metadata["score"] stays the cosine similarity between the query and the chunk, because the
# corrective-RAG heuristic grader's thresholds are calibrated on cosine scores. The new signals
# are added next to it: vector_rank, bm25_rank, rrf_score and rerank_score.
#
# Settings (see rag/config.py): HYBRID_SEARCH, RERANKER, RERANK_MODEL, RETRIEVAL_FETCH_K,
# RERANK_CANDIDATES, RRF_K.

import math
import re
import threading
from collections import Counter

from langchain_core.documents import Document

from rag.store import dedupe

# Small English stopword list: BM25 already down-weights common words through IDF, so this only
# removes words that carry no meaning at all in a study question.
STOPWORDS = frozenset("""
a an the of to in on for and or but with by from at as is are was were be been being do does did
what which who whom whose when where why how this that these those it its they them their there
can could should would will shall may might must about into than then so such not no i me my we our
you your he she his her also just only if
""".split())


def _stem(word: str) -> str:
    """Very light suffix stripping so 'networks'/'network' and 'trained'/'training' match."""
    for suffix, repl in (("ies", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)] + repl
    return word


def tokenize(text: str) -> list[str]:
    return [_stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


class BM25Index:
    """Okapi BM25 over a fixed list of chunks (no extra dependency; the corpus is small)."""

    def __init__(self, chunks: list[Document], k1: float = 1.5, b: float = 0.75):
        self.chunks = list(chunks)
        self.k1, self.b = k1, b
        self.tfs = [Counter(tokenize(c.page_content)) for c in self.chunks]
        self.lengths = [sum(tf.values()) for tf in self.tfs]
        self.avgdl = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        df = Counter(term for tf in self.tfs for term in tf)
        n = len(self.chunks)
        # BM25+ style IDF that never goes negative for very common terms.
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        terms = [t for t in dict.fromkeys(tokenize(query)) if t in self.idf]
        out = []
        for tf, dl in zip(self.tfs, self.lengths):
            s = 0.0
            for t in terms:
                f = tf.get(t)
                if f:
                    norm = self.k1 * (1 - self.b + self.b * dl / self.avgdl) if self.avgdl else self.k1
                    s += self.idf[t] * f * (self.k1 + 1) / (f + norm)
            out.append(s)
        return out

    def search(self, query: str, k: int) -> list[Document]:
        scored = [(s, i) for i, s in enumerate(self.scores(query)) if s > 0]
        scored.sort(key=lambda x: (-x[0], x[1]))
        out = []
        for s, i in scored[:k]:
            c = self.chunks[i]
            out.append(Document(page_content=c.page_content, metadata={**c.metadata, "bm25_score": s}, id=c.id))
        return out


def chunk_key(doc: Document) -> str:
    return doc.metadata.get("chunk_id") or doc.id or doc.page_content


def reciprocal_rank_fusion(rankings: list[list[Document]], rrf_k: int = 60,
                           weights: list[float] | None = None) -> list[Document]:
    """Fuse ranked lists: score(d) = sum_i w_i / (rrf_k + rank_i(d)), rank counted from 1.

    The first list's copy of a document is kept (so the vector list's cosine score survives).
    Ties are broken by the best single rank, then by order of first appearance.
    """
    weights = weights or [1.0] * len(rankings)
    fused: dict[str, dict] = {}
    for w, ranking in zip(weights, rankings):
        for rank, doc in enumerate(ranking, start=1):
            key = chunk_key(doc)
            entry = fused.setdefault(key, {"doc": doc, "score": 0.0, "best": rank, "order": len(fused)})
            entry["score"] += w / (rrf_k + rank)
            entry["best"] = min(entry["best"], rank)
    ordered = sorted(fused.values(), key=lambda e: (-e["score"], e["best"], e["order"]))
    out = []
    for e in ordered:
        d = e["doc"]
        out.append(Document(page_content=d.page_content, metadata={**d.metadata, "rrf_score": e["score"]}, id=d.id))
    return out


class CrossEncoderReranker:
    """Scores (query, passage) pairs jointly with a cross-encoder (sentence-transformers)."""

    name = "cross-encoder"

    def __init__(self, model_name: str, model=None, batch_size: int = 32):
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = model
        self._lock = threading.RLock()  # re-entrant: score() holds it while the model loads lazily

    @property
    def model(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from sentence_transformers import CrossEncoder

                    self._model = CrossEncoder(self.model_name)
        return self._model

    def score(self, query: str, docs: list[Document]) -> list[float]:
        if not docs:
            return []
        with self._lock:  # CrossEncoder.predict is not guaranteed thread-safe
            raw = self.model.predict([(query, d.page_content) for d in docs], batch_size=self.batch_size,
                                     show_progress_bar=False)
        return [float(x) for x in raw]


_rerankers: dict[str, CrossEncoderReranker] = {}


def get_reranker(name: str | None = None, model_name: str | None = None):
    """Return the configured re-ranker, or None when re-ranking is off. Models are cached per process."""
    from rag.config import RERANK_MODEL, RERANKER

    name = (name or RERANKER or "none").lower()
    if name in ("", "none", "off", "false", "0"):
        return None
    if name in ("cross-encoder", "crossencoder", "ce"):
        model_name = model_name or RERANK_MODEL
        if model_name not in _rerankers:
            _rerankers[model_name] = CrossEncoderReranker(model_name)
        return _rerankers[model_name]
    raise ValueError(f"Unknown reranker {name!r}; choose none or cross-encoder")


class RetrievalStore:
    """Adds hybrid (BM25 + vector, RRF) search and re-ranking to a chunk store.

    The wrapped store must offer search(query, k), get_by_ids(ids), all_chunks() and
    cosine_scores(query, docs). Everything else (replace_source, list_sources, vectorstore)
    is passed through.
    """

    def __init__(self, base, hybrid: bool = True, reranker=None, fetch_k: int = 20,
                 rerank_candidates: int = 20, rrf_k: int = 60):
        self.base = base
        self.hybrid = hybrid
        self.reranker = reranker
        self.fetch_k = fetch_k
        self.rerank_candidates = rerank_candidates
        self.rrf_k = rrf_k
        self._bm25: BM25Index | None = None
        self._bm25_version = None
        self._lock = threading.Lock()

    def __getattr__(self, name):  # only called for attributes not defined here
        return getattr(self.base, name)

    @property
    def mode(self) -> str:
        parts = ["hybrid" if self.hybrid else "vector"]
        if self.reranker is not None:
            parts.append(f"rerank:{self.reranker.model_name}")
        return "+".join(parts)

    # --- BM25 index ---------------------------------------------------------------------------

    def invalidate(self):
        with self._lock:
            self._bm25 = None

    def bm25(self) -> BM25Index:
        version = self.base.corpus_version() if hasattr(self.base, "corpus_version") else None
        with self._lock:
            if self._bm25 is None or version != self._bm25_version:
                self._bm25 = BM25Index(self.base.all_chunks())
                self._bm25_version = version
            return self._bm25

    def replace_source(self, source: str, chunks: list[Document]) -> int:
        n = self.base.replace_source(source, chunks)
        self.invalidate()
        return n

    # --- search ---------------------------------------------------------------------------------

    def search(self, query: str, k: int = 4) -> list[Document]:
        if not self.hybrid and self.reranker is None:
            return self.base.search(query, k=k)

        n = max(self.fetch_k, k)
        vector_hits = self.base.search(query, k=n)
        for rank, d in enumerate(vector_hits, start=1):
            d.metadata["vector_rank"] = rank

        if self.hybrid:
            keyword_hits = self.bm25().search(query, n)
            bm25_rank = {chunk_key(d): r for r, d in enumerate(keyword_hits, start=1)}
            candidates = reciprocal_rank_fusion([vector_hits, keyword_hits], rrf_k=self.rrf_k)
            for d in candidates:
                d.metadata["bm25_rank"] = bm25_rank.get(chunk_key(d))
                d.metadata.setdefault("vector_rank", None)
        else:
            candidates = vector_hits

        if self.reranker is not None:
            candidates = candidates[: max(self.rerank_candidates, k)]
            scores = self.reranker.score(query, candidates)
            for d, s in zip(candidates, scores):
                d.metadata["rerank_score"] = s
            order = sorted(range(len(candidates)), key=lambda i: (-scores[i], i))
            candidates = [candidates[i] for i in order]

        top = dedupe(candidates)[:k]
        # Keyword-only hits have no cosine score yet; the grader and the API need one.
        missing = [d for d in top if d.metadata.get("score") is None]
        if missing:
            for d, s in zip(missing, self.base.cosine_scores(query, missing)):
                d.metadata["score"] = s
        return top


def wrap_store(base, hybrid: bool | None = None, reranker: str | None = None):
    """Wrap `base` according to the settings (arguments override the environment)."""
    from rag.config import HYBRID_SEARCH, RERANK_CANDIDATES, RETRIEVAL_FETCH_K, RRF_K

    hybrid = HYBRID_SEARCH if hybrid is None else hybrid
    rr = get_reranker(reranker)
    if not hybrid and rr is None:
        return base
    return RetrievalStore(base, hybrid=hybrid, reranker=rr, fetch_k=RETRIEVAL_FETCH_K,
                          rerank_candidates=RERANK_CANDIDATES, rrf_k=RRF_K)
