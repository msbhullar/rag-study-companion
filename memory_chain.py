# memory_chain.py
# Command-line chat with conversational memory.
# Keeps the last k question/answer pairs, rewrites follow-up questions into
# standalone ones before retrieval, and prints the sources each answer cites.

from rag.config import MEMORY_TURNS
from rag.generation import answer


class ConversationBufferWindowMemory:
    """Sliding-window memory: keeps the last k exchanges as chat messages."""

    def __init__(self, k: int = MEMORY_TURNS):
        self.k = k
        self.history: list[dict] = []

    def save(self, question: str, answer_text: str):
        self.history += [{"role": "user", "content": question}, {"role": "assistant", "content": answer_text}]
        self.history = self.history[-2 * self.k:]

    def load(self) -> list[dict]:
        return list(self.history)


def build_memory_chain(k: int = MEMORY_TURNS):
    memory = ConversationBufferWindowMemory(k=k)

    def run(question: str) -> dict:
        result = answer(question, history=memory.load())
        memory.save(question, result["answer"])
        return result

    return run


def print_result(result: dict):
    print(f"\nAnswer: {result['answer']}\n")
    cited = [s for s in result["sources"] if s["n"] in result["cited"]]
    for s in cited:
        print(f"  [{s['n']}] {s['label']}")
    if cited:
        print()


def main():
    print("RAG Study Companion with memory. Type 'quit' to exit.\n")
    chat = build_memory_chain()
    while True:
        question = input("Ask a question: ").strip()
        if question.lower() in ["quit", "exit", "q"]:
            break
        if question:
            print_result(chat(question))


if __name__ == "__main__":
    main()
