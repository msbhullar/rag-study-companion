import json

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from rag.agents import extract_topic, generate_quiz_items, grade_answer, mastery_level, match_concept
from rag.generation import NO_ANSWER
from rag.grader import CORRECT, INCORRECT, Grade
from rag.learner import LearnerModel
from rag.rewrite import KeywordRewriter
from rag.study import StudySession, rule_route


class FixedGrader:
    name = "fixed"
    lower = keep = 0.3

    def __init__(self, verdict=CORRECT):
        self.verdict = verdict

    def grade(self, question, docs):
        return Grade(self.verdict, [0.9 if self.verdict == CORRECT else 0.1] * len(docs), self.name)


def items_json(*qs):
    return json.dumps({"items": [{"concept": "activation functions", "question": q,
                                  "reference_answer": "They add non-linearity.", "source": 1} for q in qs]})


def grade_json(score, confidence, feedback="Good."):
    return json.dumps({"score": score, "confidence": confidence, "feedback": feedback, "missing": []})


def session(store, responses, verdict=CORRECT, **kw):
    kw.setdefault("quiz_approval", "auto")
    kw.setdefault("grade_review", "interrupt")
    kw.setdefault("reviewer", "off")  # the reviewer agent has its own tests (tests/test_reviewer.py)
    return StudySession(store, learner=LearnerModel(":memory:"), llm=FakeListChatModel(responses=responses),
                        grader=FixedGrader(verdict), rewriter=KeywordRewriter(), web=None, **kw)


# ---------------------------------------------------------------- routing and helpers

def test_rule_routing():
    item = {"question": "Why use ReLU?"}
    assert rule_route({"message": "What is backpropagation?"}) == "tutor"
    assert rule_route({"message": "quiz me on activation functions"}) == "quiz"
    assert rule_route({"message": "How am I doing?"}) == "progress"
    assert rule_route({"message": "It adds non-linearity", "current_item": item}) == "answer"
    assert rule_route({"message": "hint please", "current_item": item}) == "hint"
    assert rule_route({"message": "skip", "current_item": item}) == "skip"
    assert rule_route({"message": "What is a neuron?", "current_item": item}) == "tutor"
    assert rule_route({"message": "anything", "action": "progress"}) == "progress"


def test_extract_topic():
    assert extract_topic("Quiz me on activation functions?") == "activation functions"
    assert extract_topic("can you quiz me about BM25") == "BM25"
    assert extract_topic("quiz me") == ""
    assert extract_topic("give me practice questions on reranking") == "reranking"


def test_mastery_level_and_concept_match():
    assert [mastery_level(m) for m in (None, 0.1, 0.6, 0.9)] == ["new", "new", "learning", "mastered"]
    assert match_concept(["activation functions", "backpropagation"], "How do activation functions work?") \
        == "activation functions"
    assert match_concept(["backpropagation"], "explain backpropagation") == "backpropagation"
    assert match_concept(["backpropagation"], "pasta") is None


def test_quiz_items_are_validated(store):
    docs = store.search("activation function", k=2)
    llm = FakeListChatModel(responses=[json.dumps({"items": [
        {"concept": "a", "question": "Good?", "reference_answer": "Yes.", "source": 1},
        {"concept": "a", "question": "Bad source?", "reference_answer": "x", "source": 9},
        {"concept": "a", "question": "", "reference_answer": "x", "source": 1},
        {"concept": "a", "question": "Old question?", "reference_answer": "x", "source": 1},
        {"concept": "a", "question": "good?", "reference_answer": "dup", "source": 2},
    ]})])
    items = generate_quiz_items("activation", docs, llm, n=5, existing=["Old question?"])
    assert [i["question"] for i in items] == ["Good?"]
    assert items[0]["sources"][0]["text"] == docs[0].page_content


def test_grade_answer_rules_and_bad_reply():
    item = {"question": "Why ReLU?", "reference_answer": "Non-linearity.", "sources": []}
    assert grade_answer(item, "I don't know", llm=None)["score"] == 0.0
    g = grade_answer(item, "something", FakeListChatModel(responses=["not json"]))
    assert g["confidence"] == 0.0  # unreadable grades go to a person
    g = grade_answer(item, "something", FakeListChatModel(responses=[grade_json(0.8, 0.9)]))
    assert g["score"] == 0.75 and g["confidence"] == 0.9  # snapped to the rubric


# ---------------------------------------------------------------- the supervisor graph

def test_tutor_is_socratic_and_cited(store):
    s = session(store, ["Good start. Non-linearity matters here [1]. What would happen without it?"])
    r = s.invoke("What does an activation function do?", learner_id="ana")
    assert r["agent"] == "tutor" and r["cited"] == [1]
    assert r["reply"].endswith("?")
    assert any("tutor: mode socratic, level new" in t for t in r["trace"])


def test_tutor_abstains_when_notes_do_not_cover_it(store):
    r = session(store, [], verdict=INCORRECT).invoke("What is the capital of Australia?")
    assert r["reply"] == NO_ANSWER


def test_quiz_then_grade_updates_learner_model(store):
    s = session(store, [items_json("Why do neurons need activation functions?", "Name two activation functions."),
                        grade_json(1, 0.95, "Exactly right.")])
    r = s.invoke("quiz me on activation functions", learner_id="ana", session_id="s1")
    assert r["agent"] == "quiz" and r["current_item"]["question"].startswith("Why do neurons")
    assert len(r["queue"]) == 1 and len(s.learner.items()) == 2  # auto-approved into the bank

    r = s.invoke("They add non-linearity", learner_id="ana", session_id="s1")
    assert r["agent"] == "answer" and r["grade"]["score"] == 1 and r["grade"]["decided_by"] == "model"
    assert r["current_item"] is None and "Mastery of *activation functions*" in r["reply"]
    assert s.learner.state("ana", "activation functions").attempts == 1

    r = s.invoke("next", learner_id="ana", session_id="s1", action="quiz")  # continues the queue, no LLM call
    assert r["current_item"]["question"] == "Name two activation functions."


def test_new_quiz_items_wait_for_human_approval(store):
    s = session(store, [items_json("Q one?", "Q two?")], quiz_approval="interrupt")
    paused = s.invoke("quiz me on activation functions", learner_id="ana", session_id="s2")
    assert paused["status"] == "interrupted" and paused["interrupt"]["type"] == "approve_quiz_items"
    items = paused["interrupt"]["items"]
    assert len(s.learner.items(status="pending")) == 2 and s.learner.items() == []

    edited = {"id": items[1]["id"], "question": "Q two, edited?"}
    done = s.resume("s2", [edited])
    assert done["status"] == "done" and done["current_item"]["question"] == "Q two, edited?"
    assert [i["question"] for i in s.learner.items()] == ["Q two, edited?"]
    assert [i["question"] for i in s.learner.items(status="rejected")] == ["Q one?"]


def test_rejecting_all_quiz_items(store):
    s = session(store, [items_json("Q one?")], quiz_approval="interrupt")
    s.invoke("quiz me on activation functions", session_id="s3")
    done = s.resume("s3", False)
    assert done["current_item"] is None and "No questions were approved" in done["reply"]


def test_uncertain_grade_goes_to_a_person(store):
    s = session(store, [items_json("Why ReLU?"), grade_json(0.5, 0.3, "Partly.")])
    s.invoke("quiz me on activation functions", learner_id="ana", session_id="s4")
    paused = s.invoke("because it is fast?", learner_id="ana", session_id="s4")
    assert paused["status"] == "interrupted" and paused["interrupt"]["type"] == "review_grade"
    assert paused["interrupt"]["proposed"]["score"] == 0.5
    assert s.learner.concepts("ana") == []  # nothing recorded until a person decides

    done = s.resume("s4", {"score": 1.0, "feedback": "Speed is a valid reason too."})
    assert done["grade"]["decided_by"] == "human" and done["grade"]["score"] == 1.0
    assert "checked by a person" in done["reply"]
    assert s.learner.state("ana", "activation functions").last_score == 1.0


def test_discarded_grade_keeps_the_question_open(store):
    s = session(store, [items_json("Why ReLU?"), grade_json(0.5, 0.2)])
    s.invoke("quiz me on activation functions", session_id="s5")
    s.invoke("hmm", session_id="s5")
    done = s.resume("s5", False)
    assert done["current_item"] is not None and "not counted" in done["reply"]


def test_confident_grade_is_not_interrupted(store):
    s = session(store, [items_json("Why ReLU?"), grade_json(0, 0.95, "No.")])
    s.invoke("quiz me on activation functions", learner_id="bo", session_id="s6")
    r = s.invoke("for colour", learner_id="bo", session_id="s6")
    assert r["status"] == "done" and "Reference answer" in r["reply"]


def test_skip_progress_and_spaced_review(store):
    s = session(store, [items_json("Why ReLU?")])
    s.invoke("quiz me on activation functions", learner_id="cy", session_id="s7")
    r = s.invoke("skip", learner_id="cy", session_id="s7")
    assert r["agent"] == "skip" and "The answer was" in r["reply"]
    r = s.invoke("how am I doing?", learner_id="cy", session_id="s7")
    assert r["agent"] == "progress" and "activation functions" in r["reply"]


def test_quiz_without_topic_asks_for_one(store):
    r = session(store, []).invoke("quiz me", learner_id="new")
    assert "What topic" in r["reply"]


def test_stream_events(store):
    s = session(store, ["Think about non-linearity [1]. Why?"])
    events = list(s.stream("What does an activation function do?", session_id="s8"))
    types = [e["type"] for e in events]
    assert types[0] == "agent" and "sources" in types and types[-1] == "done"
    assert "".join(e["content"] for e in events if e["type"] == "token") == "Think about non-linearity [1]. Why?"
    assert events[-1]["cited"] == [1] and events[-1]["agent"] == "tutor"
    # the corrective-RAG subgraph's own "sources" event is not leaked twice
    assert types.count("sources") == 1


def test_stream_interrupt_and_resume(store):
    s = session(store, [items_json("Why ReLU?")], quiz_approval="interrupt")
    first = list(s.stream("quiz me on activation functions", session_id="s9"))
    assert first[-1]["type"] == "interrupt" and first[-1]["payload"]["type"] == "approve_quiz_items"
    resumed = list(s.stream(None, session_id="s9", resume=True))
    assert any(e["type"] == "quiz_item" for e in resumed) and resumed[-1]["type"] == "done"
    assert resumed[-1]["agent"] == "quiz"


def test_history_carries_over(store):
    s = session(store, ["Hint [1]?", "More [1]?"])
    s.invoke("What does an activation function do?", session_id="s10")
    r = s.invoke("What does an activation function do?", session_id="s10")
    assert [m["role"] for m in r["history"]] == ["user", "assistant", "user", "assistant"]


def test_confident_partial_credit_still_goes_to_a_person(store):
    s = session(store, [items_json("Why ReLU?"), grade_json(0.75, 0.95, "Nearly.")])
    s.invoke("quiz me on activation functions", session_id="s11")
    paused = s.invoke("it adds non-linearity mostly", session_id="s11")
    assert paused["status"] == "interrupted" and paused["interrupt"]["proposed"]["score"] == 0.75


def test_needs_review_rules():
    from rag.agents import needs_review, review_band

    assert needs_review({"score": 1.0, "confidence": 0.5, "grader": "llm"})
    assert needs_review({"score": 0.5, "confidence": 0.99, "grader": "llm"})
    assert not needs_review({"score": 0.0, "confidence": 0.9, "grader": "llm"})
    assert not needs_review({"score": 0.0, "confidence": 1.0, "grader": "rule"})
    assert not needs_review({"score": 0.5, "confidence": 0.9, "grader": "llm"}, band=review_band(""))


# ---------------------------------------------------------------- the study planner in the graph

def with_topic_map(s):
    s.learner.add_topics([{"name": "neural networks"},
                          {"name": "activation functions", "prerequisites": ["neural networks"]}])
    return s


def test_what_should_i_study_goes_to_the_planner(store):
    assert rule_route({"message": "What should I study today?"}) == "plan"
    assert rule_route({"message": "what's due?"}) == "plan"
    s = with_topic_map(session(store, []))
    r = s.invoke("What should I study today?", learner_id="ana")
    assert r["agent"] == "plan" and r["plan"]["tasks"][0]["concept"] == "neural networks"
    assert "Learn neural networks" in r["reply"] and "activation functions* waits" in r["reply"]


def test_plain_quiz_me_follows_the_plan(store):
    s = with_topic_map(session(store, [items_json("What are neural networks made of?")]))
    r = s.invoke("quiz me", learner_id="ana", session_id="p1")
    assert r["current_item"]["concept"] == "neural networks"  # filed under the planner's topic label
    assert r["reply"].startswith("_Planner: start *neural networks*")
    assert [i["concept"] for i in s.learner.items()] == ["neural networks"]


def test_plain_quiz_me_reviews_what_is_due_first(store):
    import datetime as dt

    s = with_topic_map(session(store, []))
    [item] = s.learner.add_items([{"concept": "neural networks", "question": "Q?", "reference_answer": "A"}],
                                 status="approved")
    s.learner.record("ana", "neural networks", 1.0, item_id=item["id"],
                     now=dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=3))
    r = s.invoke("quiz me", learner_id="ana", session_id="p2")
    assert r["current_item"]["id"] == item["id"] and "_Planner: review overdue" in r["reply"]


def test_quiz_on_a_topic_with_missing_prerequisites_warns(store):
    s = with_topic_map(session(store, [items_json("Why do neurons need activation functions?")]))
    r = s.invoke("quiz me on activation functions", learner_id="ana", session_id="p3")
    assert "Heads-up: *activation functions* builds on neural networks" in r["reply"]
    assert r["current_item"]["question"].startswith("Why do neurons")


def test_tutor_is_told_about_missing_prerequisites(store):
    s = with_topic_map(session(store, ["Think about what a neuron does [1]. What happens without it?"]))
    r = s.invoke("What does an activation function do?", learner_id="ana")
    assert "tutor: planner says prerequisites not ready: neural networks" in r["trace"]
    assert r["tutor_prereqs"] == ["neural networks"]
