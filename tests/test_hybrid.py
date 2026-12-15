from langchain_core.documents import Document

from rag.hybrid import (
    BM25Index,
    RetrievalStore,
    get_reranker,
    reciprocal_rank_fusion,
    tokenize,
    wrap_store,
)
from rag.retrieval import retrieve, sentence_window_retrieve
from rag.store import MemoryChunkStore
from tests.conftest import BagOfWordsEmbeddings, make_chunks


def _doc(cid, text="x"):
    return Document(page_content=f"{text} {cid}", metadata={"chunk_id": cid}, id=cid)


class FakeReranker:
    """Prefers passages that contain a given word; records what it was asked to score."""

    name = "fake"
    model_name = "fake-model"

    def __init__(self, word):
        self.word = word
        self.calls = []

    def score(self, query, docs):
        self.calls.append([d.metadata["chunk_id"] for d in docs])
        return [1.0 if self.word in d.page_content.lower() else 0.0 for d in docs]


class ZeroEmbeddings(BagOfWordsEmbeddings):
    """Embeddings that know nothing: every vector is identical, so vector search ranks by position."""

    def _embed(self, text):
        return [1.0] + [0.0] * (self.dim - 1)


def test_tokenize_stems_and_drops_stopwords():
    assert tokenize("What are the Neural Networks?") == ["neural", "network"]
    assert tokenize("training trained trains") == ["train", "train", "train"]


def test_bm25_ranks_rare_exact_terms_first():
    chunks = make_chunks("a.pdf", [("the model uses a learning rate", 1),
                                   ("ReLU is an activation function", 1),
                                   ("the model and the model again", 2)])
    idx = BM25Index(chunks)
    hits = idx.search("relu activation", k=5)
    assert [h.metadata["chunk_id"] for h in hits] == ["a.pdf::00001"]
    assert hits[0].metadata["bm25_score"] > 0
    assert idx.search("nothing matches here", k=5) == []


def test_rrf_rewards_documents_ranked_by_both_lists():
    a, b, c, d = (_doc(x) for x in "abcd")
    fused = reciprocal_rank_fusion([[a, b, c], [c, d, b]], rrf_k=60)
    ids = [x.metadata["chunk_id"] for x in fused]
    # b and c appear in both lists, so they beat a and d which appear once.
    assert set(ids[:2]) == {"b", "c"}
    assert ids[2:] == ["a", "d"]
    assert fused[0].metadata["rrf_score"] > fused[-1].metadata["rrf_score"]


def test_rrf_keeps_the_first_lists_copy():
    v = Document(page_content="v", metadata={"chunk_id": "a", "score": 0.9}, id="a")
    k = Document(page_content="v", metadata={"chunk_id": "a", "bm25_score": 3.0}, id="a")
    [only] = reciprocal_rank_fusion([[v], [k]])
    assert only.metadata["score"] == 0.9


def test_hybrid_finds_keyword_match_that_vector_search_misses():
    chunks = make_chunks("n.pdf", [(f"filler text number {i}", 1) for i in range(30)]
                         + [("Dropout randomly zeroes activations during training.", 2)])
    base = MemoryChunkStore(chunks, embeddings=ZeroEmbeddings())
    assert "n.pdf::00030" not in [d.metadata["chunk_id"] for d in base.search("dropout", k=3)]

    hybrid = RetrievalStore(base, hybrid=True, fetch_k=5)
    hits = hybrid.search("dropout", k=3)
    # Rank 1 in BM25 ties with rank 1 in the vector list, so it lands in the top two.
    top = next(d for d in hits[:2] if d.metadata["chunk_id"] == "n.pdf::00030")
    assert top.metadata["bm25_rank"] == 1 and top.metadata["vector_rank"] is None
    # A keyword-only hit still gets a cosine score, which the CRAG grader relies on.
    assert isinstance(top.metadata["score"], float)


def test_reranker_reorders_candidates_and_keeps_cosine_score(store):
    rr = FakeReranker("sigmoid")
    wrapped = RetrievalStore(store, hybrid=True, reranker=rr, fetch_k=8, rerank_candidates=8)
    hits = wrapped.search("activation function neuron", k=2)
    assert hits[0].metadata["chunk_id"] == "notes.pdf::00003"  # the sigmoid chunk
    assert hits[0].metadata["rerank_score"] == 1.0
    assert 0.0 <= hits[0].metadata["score"] <= 1.0
    assert len(rr.calls) == 1 and len(rr.calls[0]) <= 8


def test_rerank_only_mode_skips_bm25(store):
    rr = FakeReranker("relu")
    wrapped = RetrievalStore(store, hybrid=False, reranker=rr, fetch_k=4)
    hits = wrapped.search("activation function", k=2)
    assert "bm25_rank" not in hits[0].metadata
    assert wrapped.mode == "vector+rerank:fake-model"


def test_sentence_window_still_expands_neighbours_with_hybrid(store):
    wrapped = RetrievalStore(store, hybrid=True, reranker=FakeReranker("activation"))
    docs = sentence_window_retrieve(wrapped, "activation function non-linearity", k=1, window=1)
    assert docs[0].metadata["chunk_ids"] == ["notes.pdf::00001", "notes.pdf::00002", "notes.pdf::00003"]
    ids = [cid for d in retrieve(wrapped, "activation function sigmoid ReLU neurons", k=3) for cid in d.metadata["chunk_ids"]]
    assert len(ids) == len(set(ids))


def test_off_returns_the_base_store(store):
    assert wrap_store(store, hybrid=False, reranker="none") is store
    assert get_reranker("none") is None
    wrapped = wrap_store(store, hybrid=True, reranker="none")
    assert isinstance(wrapped, RetrievalStore) and wrapped.mode == "hybrid"
    # Pass-through of the base store's other attributes.
    assert wrapped.by_id is store.by_id


def test_replace_source_rebuilds_bm25():
    class Base(MemoryChunkStore):
        def replace_source(self, source, chunks):
            self.chunks = [c for c in self.chunks if c.metadata["source"] != source] + chunks
            return len(chunks)

    base = Base(make_chunks("a.pdf", [("alpha beta", 1)]), embeddings=BagOfWordsEmbeddings())
    wrapped = RetrievalStore(base, hybrid=True)
    assert wrapped.bm25().search("gamma", 3) == []
    wrapped.replace_source("b.pdf", make_chunks("b.pdf", [("gamma delta", 1)]))
    assert [d.metadata["chunk_id"] for d in wrapped.bm25().search("gamma", 3)] == ["b.pdf::00000"]


def test_crag_runs_on_hybrid_store(store):
    from rag.crag import build_crag_graph
    from rag.grader import HeuristicGrader
    from rag.rewrite import get_rewriter

    wrapped = RetrievalStore(store, hybrid=True, reranker=FakeReranker("activation"))
    graph = build_crag_graph(wrapped, grader=HeuristicGrader(), rewriter=get_rewriter("keyword"),
                             web=None, with_generation=False)
    st = graph.invoke({"question": "What is an activation function?", "strategy": "auto"})
    assert st["route"] in ("notes", "mixed", "abstain", "web")
    assert all(isinstance(d.metadata.get("score"), float) for d in st["docs"])
