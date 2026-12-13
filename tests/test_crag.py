import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from rag.crag import NO_WEB_HINT, WEB_FOOTER, WEB_NOTICE, CragPipeline, build_crag_graph, cited_refs
from rag.generation import NO_ANSWER
from rag.grader import AMBIGUOUS, CORRECT, INCORRECT, Grade
from rag.rewrite import KeywordRewriter
from rag.web_search import StaticWebSearch, WebResult


class ScriptedGrader:
    """Returns the scripted verdicts in order (the last one repeats); scores follow the verdict."""

    name = "scripted"
    lower = keep = 0.3

    def __init__(self, *verdicts):
        self.verdicts = list(verdicts)
        self.calls = 0

    def grade(self, question, docs):
        verdict = self.verdicts[min(self.calls, len(self.verdicts) - 1)]
        self.calls += 1
        score = {CORRECT: 0.9, AMBIGUOUS: 0.4, INCORRECT: 0.1}[verdict]
        return Grade(verdict, [score] * len(docs), self.name)


class RecordingRewriter(KeywordRewriter):
    def __init__(self):
        self.seen = []

    def rewrite(self, question):
        self.seen.append(question)
        return super().rewrite(question)


class NoLLM(FakeListChatModel):
    """Fails the test if the answer model is called."""

    def _call(self, *a, **k):
        raise AssertionError("LLM should not be called")


WEB = [
    WebResult("ReLU - Wikipedia", "https://en.wikipedia.org/wiki/Rectifier_(neural_networks)", "ReLU is max(0, x).", 0.9),
    WebResult("Some blog", "https://blog.example.com/relu", "ReLU is popular.", 0.5),
]


def pipeline(store, grader, llm=None, web=None, **kw):
    return CragPipeline(store, llm=llm or NoLLM(responses=[]), grader=grader,
                        rewriter=kw.pop("rewriter", RecordingRewriter()), web=web, **kw)


def test_correct_retrieval_answers_from_notes(store):
    llm = FakeListChatModel(responses=["Sigmoid and ReLU [1]. Also see [7] and [W1]."])
    result = pipeline(store, ScriptedGrader(CORRECT), llm=llm).invoke("What are examples of activation functions?")
    assert result["route"] == "notes"
    assert all(s["kind"] == "notes" for s in result["sources"])
    assert result["cited"] == [1]  # references to passages that do not exist are dropped
    assert not any("rewrite" in step for step in result["trace"])


def test_weak_retrieval_rewrites_then_abstains_without_web(store):
    rewriter = RecordingRewriter()
    result = pipeline(store, ScriptedGrader(INCORRECT), rewriter=rewriter).invoke("What is the capital of Australia?")
    assert rewriter.seen == ["What is the capital of Australia?"]
    assert result["attempts"] == 1
    assert result["route"] == "abstain" and result["web_status"] == "disabled"
    assert result["answer"] == NO_ANSWER + NO_WEB_HINT
    assert result["sources"] == [] and result["cited"] == []


def test_rewrite_can_rescue_retrieval(store):
    llm = FakeListChatModel(responses=["Backpropagation uses gradient descent [1]."])
    grader = ScriptedGrader(INCORRECT, CORRECT)
    web = StaticWebSearch(WEB)
    result = pipeline(store, grader, llm=llm, web=web).invoke("How is the network trained?")
    assert result["route"] == "notes" and grader.calls == 2
    assert web.queries == []  # never reached the web


def test_incorrect_falls_back_to_cited_and_labelled_web_answer(store):
    llm = FakeListChatModel(responses=["ReLU outputs max(0, x) [W1]."])
    web = StaticWebSearch(WEB)
    result = pipeline(store, ScriptedGrader(INCORRECT), llm=llm, web=web).invoke("What does ReLU compute?")
    assert result["route"] == "web"
    assert web.queries == ["relu compute"]  # the rewritten query is reused for the web
    assert result["answer"].startswith(WEB_NOTICE)
    assert result["cited"] == ["W1"]
    w1 = next(s for s in result["sources"] if s["n"] == "W1")
    assert w1["kind"] == "web" and w1["url"].startswith("https://en.wikipedia.org")
    assert [s["kind"] for s in result["sources"]] == ["web", "web"]  # notes graded incorrect are not shown


def test_ambiguous_mixes_notes_and_web_with_footer(store):
    llm = FakeListChatModel(responses=["Sigmoid is in your notes [1]; ReLU is max(0, x) [W1]."])
    result = pipeline(store, ScriptedGrader(AMBIGUOUS), llm=llm, web=StaticWebSearch(WEB)).invoke(
        "What are examples of activation functions?")
    assert result["route"] == "mixed"
    kinds = [s["kind"] for s in result["sources"]]
    assert "notes" in kinds and "web" in kinds
    assert result["answer"].endswith(WEB_FOOTER)
    assert result["cited"] == [1, "W1"]


def test_ambiguous_without_web_answers_from_kept_notes(store):
    llm = FakeListChatModel(responses=["Sigmoid [1]."])
    result = pipeline(store, ScriptedGrader(AMBIGUOUS), llm=llm).invoke("What are examples of activation functions?")
    assert result["route"] == "notes" and result["web_status"] == "disabled"


def test_web_search_error_does_not_break_answering(store):
    class Broken(StaticWebSearch):
        def search(self, query, k=4):
            raise RuntimeError("rate limited")

    result = pipeline(store, ScriptedGrader(INCORRECT), web=Broken()).invoke("What is the capital of Australia?")
    assert result["route"] == "abstain" and result["web_status"] == "error"


def test_approve_fn_filters_web_sources(store):
    llm = FakeListChatModel(responses=["ReLU [W1]."])
    only_wiki = lambda q, results: [r["url"] for r in results if "wikipedia.org" in r["url"]]  # noqa: E731
    result = pipeline(store, ScriptedGrader(INCORRECT), llm=llm, web=StaticWebSearch(WEB),
                      approve_fn=only_wiki).invoke("What does ReLU compute?")
    assert [s["url"] for s in result["sources"]] == [WEB[0].url]


def test_human_approval_interrupt_and_resume(store):
    llm = FakeListChatModel(responses=["ReLU is popular [W1]."])
    p = pipeline(store, ScriptedGrader(INCORRECT), llm=llm, web=StaticWebSearch(WEB), approval="interrupt")
    paused = p.invoke("What does ReLU compute?")
    assert paused["status"] == "interrupted"
    assert paused["interrupt"]["type"] == "approve_web_sources"
    assert [r["url"] for r in paused["interrupt"]["results"]] == [w.url for w in WEB]

    done = p.resume(paused["thread_id"], [WEB[1].url])
    assert done["status"] == "done" and done["route"] == "web"
    assert [s["url"] for s in done["sources"]] == [WEB[1].url]


def test_rejecting_all_web_sources_abstains(store):
    p = pipeline(store, ScriptedGrader(INCORRECT), web=StaticWebSearch(WEB), approval="interrupt")
    paused = p.invoke("What does ReLU compute?")
    done = p.resume(paused["thread_id"], False)
    assert done["route"] == "abstain" and done["web_status"] == "rejected"
    assert done["answer"] == NO_ANSWER


def test_stream_events_and_interrupt(store):
    llm = FakeListChatModel(responses=["Sigmoid [1]."])
    events = list(pipeline(store, ScriptedGrader(CORRECT), llm=llm).stream("What are examples of activation functions?"))
    assert events[0]["type"] == "sources" and events[0]["route"] == "notes"
    assert "".join(e["content"] for e in events if e["type"] == "token") == "Sigmoid [1]."
    assert events[-1] == {"type": "done", "cited": [1]}

    p = pipeline(store, ScriptedGrader(INCORRECT), llm=FakeListChatModel(responses=["ReLU [W1]."]),
                 web=StaticWebSearch(WEB), approval="interrupt")
    first = list(p.stream("What does ReLU compute?"))
    assert first[-1]["type"] == "interrupt"
    resumed = list(p.stream(None, thread_id=first[-1]["thread_id"], resume=True))
    assert resumed[0]["type"] == "sources" and resumed[0]["route"] == "web"
    assert resumed[-1] == {"type": "done", "cited": ["W1"]}


def test_retrieval_only_graph_stops_before_generation(store):
    graph = build_crag_graph(store, grader=ScriptedGrader(CORRECT), rewriter=KeywordRewriter(), web=None,
                             with_generation=False)
    state = graph.invoke({"question": "What is backpropagation?"})
    assert state["route"] == "notes" and "answer" not in state


def test_follow_up_is_condensed_before_grading(store):
    llm = FakeListChatModel(responses=["What are examples of activation functions?", "Sigmoid [1]."])
    history = [{"role": "user", "content": "What is an activation function?"},
               {"role": "assistant", "content": "It adds non-linearity [1]."}]
    result = pipeline(store, ScriptedGrader(CORRECT), llm=llm).invoke("Examples of it?", history=history)
    assert result["standalone_question"] == "What are examples of activation functions?"


@pytest.mark.parametrize("text,refs", [("a [2][1] b [W2] [W1] [1]", [1, 2, "W1", "W2"]), ("none", [])])
def test_cited_refs(text, refs):
    assert cited_refs(text) == refs
