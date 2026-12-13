from langchain_core.language_models.fake_chat_models import FakeListChatModel

from rag import generation


def test_stream_answer_events_and_citations(store):
    llm = FakeListChatModel(responses=["ReLU and sigmoid are examples [1]."])
    events = list(generation.stream_answer("What are examples of activation functions?", store=store, llm=llm, pipeline="baseline"))
    assert events[0]["type"] == "sources" and events[0]["sources"][0]["n"] == 1
    tokens = "".join(e["content"] for e in events if e["type"] == "token")
    assert tokens == "ReLU and sigmoid are examples [1]."
    assert events[-1] == {"type": "done", "cited": [1]}


def test_follow_up_is_condensed_before_retrieval(store):
    llm = FakeListChatModel(responses=["What are examples of activation functions?", "Sigmoid and ReLU [1]."])
    history = [
        {"role": "user", "content": "What is an activation function?"},
        {"role": "assistant", "content": "It adds non-linearity [1]."},
    ]
    result = generation.answer("What are some examples of it?", history=history, store=store, llm=llm, pipeline="baseline")
    assert result["standalone_question"] == "What are examples of activation functions?"
    assert any("sigmoid" in d.page_content.lower() for d in result["docs"])
    # history is sent to the LLM as chat messages before the new question
    roles = [m.type for m in result["messages"]]
    assert roles == ["system", "human", "ai", "human"]


def test_history_window():
    hist = [{"role": "user" if i % 2 == 0 else "assistant", "content": str(i)} for i in range(10)]
    assert [m["content"] for m in generation.normalize_history(hist, max_turns=3)] == ["4", "5", "6", "7", "8", "9"]
