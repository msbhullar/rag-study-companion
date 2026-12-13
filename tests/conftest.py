import hashlib
import os
import re
import sys

import numpy as np
import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag.chunking import make_chunk_id  # noqa: E402
from rag.store import MemoryChunkStore  # noqa: E402


class BagOfWordsEmbeddings(Embeddings):
    """Tiny deterministic embedding so tests need no model download."""

    dim = 256

    def _embed(self, text):
        v = np.zeros(self.dim)
        for w in re.findall(r"[a-z0-9]+", text.lower()):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
        return v.tolist()

    def embed_documents(self, texts):
        return [self._embed(t) for t in texts]

    def embed_query(self, text):
        return self._embed(text)


def make_chunks(source, texts_and_pages):
    return [
        Document(
            page_content=text,
            metadata={"source": source, "page": page, "chunk_index": i, "chunk_id": make_chunk_id(source, i)},
            id=make_chunk_id(source, i),
        )
        for i, (text, page) in enumerate(texts_and_pages)
    ]


@pytest.fixture
def store():
    chunks = make_chunks(
        "notes.pdf",
        [
            ("Introduction to the course and the grading policy.", 1),
            ("Neural networks are layers of neurons.", 2),
            ("An activation function adds non-linearity to a neuron.", 2),
            ("Examples are sigmoid and ReLU.", 3),
            ("Backpropagation trains the network with gradient descent.", 4),
            ("The quiz is due Sunday.", 5),
        ],
    ) + make_chunks("other.pdf", [("Pasta recipes and cooking times.", 1), ("Bake bread at high heat.", 1)])
    return MemoryChunkStore(chunks, embeddings=BagOfWordsEmbeddings())
