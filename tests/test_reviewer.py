import json

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from rag.generation import NO_ANSWER
from rag.learner import LearnerModel
from rag.reviewer import review_grade, review_quiz_items, review_tutor, tutor_rule_issues
from rag.rewrite import KeywordRewriter
from rag.study import UNVERIFIED_NOTE, StudySession
from tests.test_study import FixedGrader, grade_json, items_json

OK_TUTOR = json.dumps({"unsupported": [], "bad_citations": [], "gives_away": False, "feedback": ""})
BAD_TUTOR = json.dumps({"unsupported": ["ReLU was invented in 2030"], "bad_citations": [], "gives_away": False,
                        "feedback": "Remove the claim about 2030; the notes do not say it."})


def quiz_review_json(*oks):
    return json.dumps({"items": [{"n": n, "answerable": ok, "key_correct": ok, "unambiguous": True,
                                  "problem": "" if ok else "key not in the passage"} for n, ok in enumerate(oks, 1)]})


def grade_review_json(score, consistent=True, critique=""):
    return json.dumps({"score": score, "feedback_consistent": consistent, "critique": critique})


def session(store, responses, reviews, **kw):
    kw.setdefault("quiz_approval", "auto")
    kw.setdefault("grade_review", "interrupt")
    return StudySession(store, learner=LearnerModel(":memory:"), llm=FakeListChatModel(responses=responses),
                        reviewer_llm=FakeListChatModel(responses=reviews), grader=FixedGrader(),
                        rewriter=KeywordRewriter(), web=None, reviewer="llm", **kw)


# ---------------------------------------------------------------- the checks on their own

def test_tutor_rule_checks():
    assert tutor_rule_issues("Think about non-linearity [1]. Why?", 2) == []
    assert tutor_rule_issues("Think about non-linearity. Why?", 2) == ["cites no passage"]
    assert "do not exist" in tutor_rule_issues("See [5].", 2)[0]
    assert tutor_rule_issues(NO_ANSWER, 0) == []


def test_review_tutor(store):
    docs = store.search("activation function", k=2)
    r = review_tutor("Why ReLU?", "No citation here.", docs, llm=None)  # rules fail first: no LLM call
    assert not r["ok"] and r["checker"] == "rules"
    r = review_tutor("Why ReLU?", "ReLU was invented in 2030 [1]. Why?", docs, FakeListChatModel(responses=[BAD_TUTOR]))
    assert not r["ok"] and r["unsupported"] == ["ReLU was invented in 2030"] and "2030" in r["feedback"]
    r = review_tutor("Why ReLU?", "Hint [1]. Why?", docs, FakeListChatModel(responses=[OK_TUTOR]))
    assert r["ok"] and r["checker"] == "llm"
    r = review_tutor("Why ReLU?", "Hint [1]. Why?", docs, FakeListChatModel(responses=["not json"]))
    assert r["ok"] and r["checker"] == "unavailable"  # an unreadable review never blocks the student
    gives = json.dumps({"unsupported": [], "bad_citations": [], "gives_away": True, "feedback": "Too much."})
    assert not review_tutor("Q?", "All of it [1].", docs, FakeListChatModel(responses=[gives]))["ok"]
    assert review_tutor("Q?", "All of it [1].", docs, FakeListChatModel(responses=[gives]), mode="explain")["ok"]


def test_review_quiz_items():
    src = [{"text": "Activation functions add non-linearity so networks can model complex functions."}]
    items = [{"question": "Why activations?", "reference_answer": "They add non-linearity.", "sources": src},
             {"question": "Who made ReLU?", "reference_answer": "Geoffrey Hinton in 1990 at Toronto.", "sources": src}]
    reviews = review_quiz_items(items, FakeListChatModel(responses=[quiz_review_json(True, False)]))
    assert reviews[0]["ok"] and not reviews[1]["ok"]
    assert any("almost no terms" in i for i in reviews[1]["issues"])  # rule check
    assert any("reference answer is wrong" in i for i in reviews[1]["issues"])  # LLM check


def test_review_grade():
    item = {"question": "Why ReLU?", "reference_answer": "Non-linearity.", "sources": []}
    g = {"score": 1.0, "confidence": 0.9, "feedback": "Great.", "grader": "llm"}
    r = review_grade(item, "for speed", g, FakeListChatModel(responses=[grade_review_json(0, critique="Wrong idea.")]))
    assert not r["ok"] and r["score"] == 0 and r["gap"] == 1.0 and r["feedback"] == "Wrong idea."
    assert review_grade(item, "x", g, FakeListChatModel(responses=[grade_review_json(0.75)]))["ok"]
    assert not review_grade(item, "x", g, FakeListChatModel(responses=[grade_review_json(1, consistent=False)]))["ok"]
    assert review_grade(item, "", {**g, "grader": "rule"}, llm=None)["checker"] == "rules"


# ---------------------------------------------------------------- in the supervisor graph

def test_tutor_reply_is_sent_back_and_revised(store):
    s = session(store, ["ReLU was invented in 2030 [1]. Why?", "Think about non-linearity [1]. What would break?"],
                [BAD_TUTOR, OK_TUTOR])
    events = list(s.stream("What does an activation function do?", session_id="r1"))
    types = [e["type"] for e in events]
    assert "revise" in types and types.count("review") == 2
    after = types.index("revise")
    revised = "".join(e["content"] for e in events[after:] if e["type"] == "token")
    assert revised == "Think about non-linearity [1]. What would break?"
    state = s.graph.get_state({"configurable": {"thread_id": "r1"}}).values
    assert state["reply"] == revised and state["revisions"] == 1 and state["review"]["ok"]
    assert s.learner.flags() == []


def test_tutor_reply_still_failing_is_flagged(store):
    s = session(store, ["ReLU was invented in 2030 [1]. Why?", "Still 2030 [1]. Why?"], [BAD_TUTOR, BAD_TUTOR])
    r = s.invoke("What does an activation function do?", learner_id="ana")
    assert r["reply"].startswith("Still 2030 [1]. Why?") and r["reply"].endswith(UNVERIFIED_NOTE)
    assert r["review"]["flagged"] and any("flagged for a person" in t for t in r["trace"])
    flags = s.learner.flags()
    assert len(flags) == 1 and flags[0]["kind"] == "tutor" and flags[0]["learner"] == "ana"


def test_good_tutor_reply_passes(store):
    s = session(store, ["Think about non-linearity [1]. Why?"], [OK_TUTOR])
    r = s.invoke("What does an activation function do?")
    assert r["reply"] == "Think about non-linearity [1]. Why?" and r["revisions"] == 0


def test_bad_quiz_item_is_replaced(store):
    s = session(store, [items_json("Q one?", "Q two?"), items_json("Q three?")],
                [quiz_review_json(True, False), quiz_review_json(True)])
    r = s.invoke("quiz me on activation functions", session_id="r2")
    assert r["status"] == "done"
    assert sorted(i["question"] for i in s.learner.items()) == ["Q one?", "Q three?"]
    assert [i["question"] for i in s.learner.items(status="rejected")] == ["Q two?"]
    assert all("review" not in i for i in r["queue"] + [r["current_item"]])


def test_flagged_quiz_item_goes_to_a_person_even_with_auto_approval(store):
    s = session(store, [items_json("Q one?", "Q two?"), items_json("Q three?")],
                [quiz_review_json(True, False), quiz_review_json(False)])
    paused = s.invoke("quiz me on activation functions", session_id="r3")
    assert paused["status"] == "interrupted"
    asked = paused["interrupt"]["items"]
    assert [i["question"] for i in asked] == ["Q three?"] and asked[0]["review"]["flagged"]
    done = s.resume("r3", False)
    assert [i["question"] for i in s.learner.items()] == ["Q one?"]
    assert done["current_item"]["question"] == "Q one?"


def test_disputed_grade_is_regraded(store):
    s = session(store, [items_json("Why ReLU?"), grade_json(1, 0.95, "Perfect."), grade_json(0, 0.9, "Not quite.")],
                [quiz_review_json(True), grade_review_json(0, critique="Speed is not in the reference.")])
    s.invoke("quiz me on activation functions", learner_id="bo", session_id="r4")
    r = s.invoke("because it is fast", learner_id="bo", session_id="r4")
    assert r["status"] == "done" and r["grade"]["score"] == 0
    assert r["grade"]["review"]["resolved"] == "regrade agrees"
    assert s.learner.state("bo", "activation functions").last_score == 0


def test_grade_still_disputed_goes_to_a_person(store):
    s = session(store, [items_json("Why ReLU?"), grade_json(1, 0.95, "Perfect."), grade_json(1, 0.95, "Still perfect.")],
                [quiz_review_json(True), grade_review_json(0, critique="Speed is not in the reference.")])
    s.invoke("quiz me on activation functions", learner_id="bo", session_id="r5")
    paused = s.invoke("because it is fast", learner_id="bo", session_id="r5")
    assert paused["status"] == "interrupted" and paused["interrupt"]["type"] == "review_grade"
    assert paused["interrupt"]["proposed"]["score"] == 1 and paused["interrupt"]["reviewer"]["score"] == 0
    assert s.learner.concepts("bo") == []
    done = s.resume("r5", {"score": 0.0})
    assert done["grade"]["decided_by"] == "human" and done["grade"]["score"] == 0


def test_agreed_grade_passes_without_a_person(store):
    s = session(store, [items_json("Why ReLU?"), grade_json(1, 0.95, "Perfect.")],
                [quiz_review_json(True), grade_review_json(1)])
    s.invoke("quiz me on activation functions", session_id="r6")
    r = s.invoke("They add non-linearity", session_id="r6")
    assert r["status"] == "done" and r["grade"]["decided_by"] == "model" and r["grade"]["review"]["ok"]
