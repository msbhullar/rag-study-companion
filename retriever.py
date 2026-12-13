# retriever.py
# Basic semantic retrieval: embed the query and return the top-k chunks from pgvector.

from rag.retrieval import basic_retrieve
from rag.store import get_store


def get_retriever(k: int = 4):
    """LangChain retriever over the pgvector collection (used by chain.py)."""
    return get_store().vectorstore.as_retriever(search_kwargs={"k": k})


def retrieve(query: str, k: int = 4):
    results = basic_retrieve(get_store(), query, k=k)
    print(f"\nQuery: {query}")
    print(f"Found {len(results)} relevant chunks:\n")
    for i, doc in enumerate(results):
        print(f"--- Chunk {i+1} ({doc.metadata['source']}, page {doc.metadata['page']}) ---")
        print(doc.page_content[:300])
        print()
    return results


if __name__ == "__main__":
    retrieve("What is the main topic of this document?")
