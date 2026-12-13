from rag.retrieval import _join_texts, auto_merging_retrieve, query_router, sentence_window_retrieve


def test_router():
    assert query_router("Summarize module 6") == "auto_merging"
    assert query_router("what topics are covered") == "auto_merging"
    assert query_router("What is ReLU?") == "sentence_window"
    assert query_router("tell me about module 6") == "sentence_window"


def test_sentence_window_returns_neighbouring_chunks_in_order(store):
    docs = sentence_window_retrieve(store, "activation function non-linearity", k=1, window=1)
    assert len(docs) == 1
    d = docs[0]
    assert d.metadata["chunk_ids"] == ["notes.pdf::00001", "notes.pdf::00002", "notes.pdf::00003"]
    text = d.page_content
    assert text.index("Neural networks") < text.index("activation function") < text.index("sigmoid")
    assert d.metadata["pages"] == [2, 3]


def test_sentence_window_merges_overlapping_windows(store):
    docs = sentence_window_retrieve(store, "activation function sigmoid ReLU neurons", k=3, window=1)
    ids = [cid for d in docs for cid in d.metadata["chunk_ids"]]
    assert len(ids) == len(set(ids)), "a chunk must not appear in two passages"


def test_auto_merging_groups_same_page(store):
    docs = auto_merging_retrieve(store, "neural networks neurons activation function", k=2)
    assert docs[0].metadata["chunk_ids"] == ["notes.pdf::00001", "notes.pdf::00002"]
    assert docs[0].metadata["pages"] == [2]


def test_join_removes_chunk_overlap():
    assert _join_texts(["the quick brown fox", "brown fox jumps"]) == "the quick brown fox jumps"
    assert _join_texts(["abc", "xyz"]) == "abc\nxyz"
