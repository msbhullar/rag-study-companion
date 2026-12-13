# rag/config.py
# Central settings and cached model/client factories.
# Every other module gets embeddings, the LLM and the DB URL from here,
# so the model is loaded once per process instead of once per request.

import os
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "study_docs")

# gpt-3.5-turbo was shut down by OpenAI on 2026-10-23, so the default is now its
# recommended replacement. Override with OPENAI_MODEL in .env.
LLM_MODEL = os.getenv("OPENAI_MODEL", "gpt-5.6-terra")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", LLM_MODEL)

# Chunking (characters, not tokens: RecursiveCharacterTextSplitter counts characters).
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "512"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))

# Number of previous question/answer pairs kept as conversation memory.
MEMORY_TURNS = int(os.getenv("MEMORY_TURNS", "3"))


def database_url() -> str:
    """Return DATABASE_URL in the SQLAlchemy + psycopg3 form langchain-postgres expects."""
    url = os.getenv("DATABASE_URL", "postgresql://postgres:password@localhost:5432/studydb")
    if url.startswith("postgresql://"):
        url = "postgresql+psycopg://" + url[len("postgresql://"):]
    elif url.startswith("postgres://"):
        url = "postgresql+psycopg://" + url[len("postgres://"):]
    return url


@lru_cache(maxsize=1)
def get_embeddings():
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


def get_llm(model: str | None = None, streaming: bool = False):
    from langchain_openai import ChatOpenAI

    kwargs = {"model": model or LLM_MODEL, "streaming": streaming}
    # Newer reasoning models reject a custom temperature, so only send one if asked.
    temperature = os.getenv("LLM_TEMPERATURE")
    if temperature is not None:
        kwargs["temperature"] = float(temperature)
    return ChatOpenAI(**kwargs)


def has_openai_key() -> bool:
    return bool(os.getenv("OPENAI_API_KEY"))
