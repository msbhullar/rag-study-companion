import pytest
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from rag import grader as g
from rag.rewrite import KeywordRewriter, get_rewriter


def doc(text, score):
    return Document(page_content=text, metadata={"score": score})


@pytest.mark.parametrize("scores,verdict", [
    ([0.9, 0.1], g.CORRECT),
    ([0.4, 0.1], g.AMBIGUOUS),
    ([0.1, 0.2], g.INCORRECT),
    ([], g.INCORRECT),
])
def test_verdict_from_scores(scores, verdict):
    assert g.verdict_from_scores(scores, upper=0.5, lower=0.3) == verdict


def test_key_terms_drop_question_words():
    assert g.key_terms("What is the role of the activation function in neural networks?") == \
        ["activation", "function", "neural", "networks"]


def test_term_coverage_stems_plurals():
    assert g.term_coverage("neural networks", "A neural network has layers.") == 1.0
    assert g.term_coverage("capital of Australia", "Neural networks have layers.") == 0.0


def test_heuristic_grader_separates_on_and_off_topic():
    grader = g.HeuristicGrader(upper=0.5, lower=0.35, keep=0.25)
    on = doc("An activation function adds non-linearity to a neuron.", 0.6)
    off = doc("Bake bread at high heat.", 0.05)
    grade = grader.grade("What does an activation function add to a neuron?", [on, off])
    assert grade.verdict == g.CORRECT
    assert grade.relevant([on, off], grader.keep) == [on]
    assert grader.grade("What is the capital of Australia?", [off]).verdict == g.INCORRECT


def test_llm_grader_parses_scores():
    llm = FakeListChatModel(responses=['```json\n{"scores": [2, 0]}\n```'])
    grade = g.LLMGrader(llm=llm).grade("q", [doc("a", 0.1), doc("b", 0.1)])
    assert grade.scores == [1.0, 0.0] and grade.verdict == g.CORRECT


def test_llm_grader_unparseable_reply_is_ambiguous_not_dropped():
    grade = g.LLMGrader(llm=FakeListChatModel(responses=["no idea"])).grade("q", [doc("a", 0.1)])
    assert grade.scores == [0.5] and grade.verdict == g.AMBIGUOUS


def test_llm_grader_no_docs_is_incorrect():
    assert g.LLMGrader(llm=FakeListChatModel(responses=[])).grade("q", []).verdict == g.INCORRECT


def test_factories_fall_back_without_openai_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert isinstance(g.get_grader("auto"), g.HeuristicGrader)
    assert isinstance(get_rewriter("auto"), KeywordRewriter)
    with pytest.raises(ValueError):
        g.get_grader("nope")


def test_keyword_rewriter():
    assert KeywordRewriter().rewrite("What is the capital of Australia?") == "capital australia"
    assert KeywordRewriter().rewrite("What is it?") == "What is it?"
