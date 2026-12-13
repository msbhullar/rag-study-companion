# advanced_retriever.py
# Sentence-window and auto-merging retrieval plus the query router.
# The implementations live in rag/retrieval.py; this file keeps the original
# entry point and a small command-line demo.

import sys

from rag.retrieval import (  # noqa: F401  (re-exported for backwards compatibility)
    auto_merging_retrieve,
    query_router,
    retrieve,
    sentence_window_retrieve,
)
from rag.store import get_store


def advanced_retrieve(query: str, verbose: bool = True):
    strategy = query_router(query)
    docs = retrieve(get_store(), query, strategy=strategy)
    if verbose:
        print(f"\nQuery: {query}")
        print(f"Router selected: {strategy}\n")
        for i, doc in enumerate(docs):
            m = doc.metadata
            print(f"--- Result {i+1} ({m['source']}, pages {m['pages']}, chunks {len(m['chunk_ids'])}) ---")
            print(doc.page_content[:300])
            print()
    return docs


if __name__ == "__main__":
    queries = sys.argv[1:] or ["what is an activation function", "summarize everything in module 6"]
    for q in queries:
        advanced_retrieve(q)
        print("=" * 60)
