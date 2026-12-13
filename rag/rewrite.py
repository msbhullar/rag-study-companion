# rag/rewrite.py
# Query rewriting for corrective RAG. When the grader says the notes do not cover the
# question, the question is rewritten into a better search query and retrieval is
# tried again; the same query is used for web search if the retry also fails.
#
#   LLMRewriter        asks the chat model for a keyword-rich search query
#   KeywordRewriter    no API calls: keeps the question's key terms (drops question words
#                      and filler), which often helps embedding search on short notes

import os

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from rag.grader import key_terms

REWRITE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You improve search queries. Rewrite the student's question into one short search query "
            "that would find the answer in lecture notes or on the web: keep the technical terms, "
            "expand abbreviations, add one or two close synonyms. Return only the query.",
        ),
        ("human", "Question: {question}\n\nSearch query:"),
    ]
)


class KeywordRewriter:
    name = "keyword"

    def rewrite(self, question: str) -> str:
        terms = key_terms(question)
        return " ".join(terms) if terms else question


class LLMRewriter:
    name = "llm"

    def __init__(self, llm=None):
        from rag.config import get_llm

        self.chain = REWRITE_PROMPT | (llm or get_llm()) | StrOutputParser()

    def rewrite(self, question: str) -> str:
        query = self.chain.invoke({"question": question}).strip().strip('"')
        return query or question


def get_rewriter(kind: str | None = None, llm=None):
    """kind: "auto" (LLM if OPENAI_API_KEY is set, else keyword), "llm" or "keyword"."""
    from rag.config import has_openai_key

    kind = (kind or os.getenv("REWRITER", "auto")).lower()
    if kind == "auto":
        kind = "llm" if has_openai_key() else "keyword"
    if kind == "llm":
        return LLMRewriter(llm=llm)
    if kind == "keyword":
        return KeywordRewriter()
    raise ValueError(f"Unknown REWRITER {kind!r}; choose auto, llm or keyword")
