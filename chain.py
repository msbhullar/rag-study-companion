# chain.py
# The simplest version of the pipeline as one LangChain LCEL chain:
# basic top-4 retrieval -> numbered context -> prompt -> LLM -> string.
# The app itself uses rag/generation.py, which adds routing, memory and streaming.

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

from rag.config import get_llm
from rag.generation import SYSTEM_PROMPT, format_context
from rag.retrieval import basic_retrieve
from rag.store import get_store


def build_chain():
    prompt = ChatPromptTemplate.from_messages(
        [("system", SYSTEM_PROMPT), ("human", "Context:\n{context}\n\nQuestion: {question}")]
    )
    retrieve_and_format = RunnableLambda(lambda q: format_context(basic_retrieve(get_store(), q, k=4)))
    return (
        {"context": retrieve_and_format, "question": RunnablePassthrough()}
        | prompt
        | get_llm()
        | StrOutputParser()
    )


def ask(question: str):
    answer = build_chain().invoke(question)
    print(f"\nQuestion: {question}")
    print(f"\nAnswer: {answer}")


if __name__ == "__main__":
    ask("What tasks are due in module 6?")
