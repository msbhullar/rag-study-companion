import datetime as dt
import json

from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from rag.learner import LearnerModel
from rag.planner import Planner, creates_cycle, decide_topics, describe_plan, propose_topics

T0 = dt.datetime(2026, 12, 1, 12, tzinfo=dt.timezone.utc)
DAY = dt.timedelta(days=1)


def model_with_map():
    lm = LearnerModel(":memory:")
    lm.add_topics([
        {"name": "embeddings"},
        {"name": "vector search", "prerequisites": ["embeddings"]},
        {"name": "chunking"},
        {"name": "retrieval", "prerequisites": ["vector search", "chunking"]},
        {"name": "reranking", "prerequisites": ["retrieval"]},
    ])
    return lm


def kinds(plan):
    return [(t["kind"], t["concept"]) for t in plan["tasks"]]


def test_new_student_starts_with_topics_that_have_no_prerequisites():
    p = Planner(model_with_map()).plan("ana", T0)
    assert {c for _, c in kinds(p)} == {"embeddings", "chunking"}
    assert all(k == "learn" for k, _ in kinds(p))
    assert kinds(p)[0] == ("learn", "embeddings")  # unlocks more topics, so first
    assert {b["concept"] for b in p["blocked"]} == {"vector search", "retrieval", "reranking"}
    assert p["counts"] == {"topics": 5, "started": 0, "mastered": 0, "due": 0}


def test_mastering_a_prerequisite_unlocks_the_next_topic():
    lm = model_with_map()
    for i in range(4):
        lm.record("ana", "embeddings", 1.0, now=T0 + i * 7 * DAY)
    p = Planner(lm).plan("ana", T0 + 22 * DAY)
    assert ("learn", "vector search") in kinds(p)
    assert "vector search" not in {b["concept"] for b in p["blocked"]}


def test_due_reviews_come_first_most_overdue_first():
    lm = model_with_map()
    lm.record("ana", "chunking", 1.0, now=T0)            # due T0 + 1 day
    lm.record("ana", "embeddings", 1.0, now=T0 - 3 * DAY)  # due T0 - 2 days
    p = Planner(lm).plan("ana", T0 + 2 * DAY)
    assert kinds(p)[:2] == [("review", "embeddings"), ("review", "chunking")]
    assert "overdue by 4 days" in p["tasks"][0]["reason"]
    assert p["counts"]["due"] == 2


def test_stuck_on_a_topic_recommends_its_missing_prerequisite():
    lm = model_with_map()
    # the student jumped ahead to retrieval and failed it; vector search (and embeddings) are not known
    lm.record("ana", "retrieval", 0.0, now=T0)
    lm.record("ana", "chunking", 1.0, now=T0)
    lm.record("ana", "chunking", 1.0, now=T0 + DAY)
    p = Planner(lm).plan("ana", T0 + 2 * DAY / 3)  # nothing due yet
    tasks = {t["concept"]: t for t in p["tasks"]}
    assert "retrieval" not in tasks  # blocked, not drilled
    assert {"concept": "retrieval", "blocked_by": ["vector search"]} in p["blocked"]
    # vector search itself needs embeddings first: the deepest unmet prerequisite is recommended
    assert tasks["embeddings"]["kind"] == "prerequisite" and "needed before vector search" in tasks["embeddings"]["reason"]
    assert p["tasks"][0]["concept"] == "embeddings"


def test_weak_topic_without_prerequisites_is_practised_and_mastered_ones_rest():
    lm = model_with_map()
    lm.record("ana", "chunking", 0.25, now=T0)
    for i in range(4):
        lm.record("ana", "embeddings", 1.0, now=T0 - 30 * DAY + i * 7 * DAY)
    p = Planner(lm).plan("ana", T0 + DAY / 2)
    assert ("practice", "chunking") in kinds(p)
    assert kinds(p)[-1] == ("refresh", "embeddings")  # mastered, not due: only an optional extra, last
    assert Planner(lm).plan("ana", T0 + DAY / 2, limit=2)["tasks"][-1]["kind"] != "refresh"


def test_when_everything_is_mastered_the_plan_offers_refreshes():
    lm = LearnerModel(":memory:")
    for c, start in (("a", 0), ("b", 3)):
        for i in range(4):
            lm.record("ana", c, 1.0, now=T0 + (start + i * 7) * DAY)
    p = Planner(lm).plan("ana", T0 + 30 * DAY)
    assert [k for k, _ in kinds(p)] == ["refresh", "refresh"]
    assert kinds(p)[0][1] == "a"  # further through its interval
    assert describe_plan(p).startswith("Nothing is due")


def test_concepts_outside_the_map_are_planned_too():
    lm = LearnerModel(":memory:")
    lm.record("bo", "bm25", 0.0, now=T0)
    p = Planner(lm).plan("bo", T0 + DAY / 2)
    assert kinds(p) == [("practice", "bm25")]
    assert Planner(lm).plan("someone else", T0)["tasks"] == []


def test_plan_survives_a_cycle_in_the_topic_map():
    lm = LearnerModel(":memory:")
    lm.add_topics([{"name": "a", "prerequisites": ["b"]}, {"name": "b", "prerequisites": ["a"]}, {"name": "c"}])
    lm.record("ana", "a", 0.0, now=T0)
    p = Planner(lm).plan("ana", T0 + DAY / 2)
    assert ("learn", "c") in kinds(p)


def test_creates_cycle():
    graph = {"b": ["a"], "c": ["b"]}
    assert creates_cycle(graph, "a", ["c"])
    assert not creates_cycle(graph, "d", ["c"])


def test_approved_quiz_items_join_the_topic_map():
    lm = LearnerModel(":memory:")
    lm.add_items([{"concept": "BM25", "question": "Q?", "reference_answer": "A"}], status="pending")
    assert lm.topics() == []
    lm.add_items([{"concept": "BM25", "question": "Q?", "reference_answer": "A"}], status="approved")
    assert [t["name"] for t in lm.topics()] == ["bm25"]
    lm.add_topics([{"name": "bm25", "prerequisites": ["tf-idf"]}])
    lm.add_items([{"concept": "bm25", "question": "Q2?", "reference_answer": "A"}], status="approved")
    assert lm.topics()[0]["prerequisites"] == ["tf-idf"]  # a later quiz item keeps the edited prerequisites


def test_topic_map_persists_to_file(tmp_path):
    path = str(tmp_path / "learner.db")
    LearnerModel(path).add_topics([{"name": "retrieval", "prerequisites": ["embeddings"]}])
    LearnerModel(path).record("ana", "embeddings", 1.0, now=T0)
    p = Planner(LearnerModel(path)).plan("ana", T0 + DAY / 2)
    assert p["counts"]["topics"] == 2 and p["counts"]["started"] == 1


def test_propose_topics_cleans_the_model_reply():
    docs = [Document(page_content="Embeddings map text to vectors. Retrieval uses vector search.", metadata={})]
    reply = json.dumps({"topics": [
        {"name": "Embeddings", "description": "text as vectors", "prerequisites": []},
        {"name": "Vector Search", "prerequisites": ["embeddings", "linear algebra"]},  # unknown prereq dropped
        {"name": "Retrieval", "prerequisites": ["vector search", "Retrieval"]},     # self-loop dropped
        {"name": "embeddings", "prerequisites": ["retrieval"]},                     # would close a cycle
        {"name": ""},
    ]})
    topics = {t["name"]: t["prerequisites"] for t in propose_topics(docs, FakeListChatModel(responses=[reply]))}
    assert topics["vector search"] == ["embeddings"]
    assert topics["retrieval"] == ["vector search"]
    assert "embeddings" not in [p for ps in topics.values() for p in ps if p == "retrieval"]
    assert not creates_cycle({k: v for k, v in topics.items() if k != "embeddings"}, "embeddings",
                             topics["embeddings"])
    assert propose_topics(docs, FakeListChatModel(responses=["not json"])) == []


def test_person_decides_on_proposed_topics():
    lm = LearnerModel(":memory:")
    lm.add_topics([{"name": "embeddings"}, {"name": "vector search", "prerequisites": ["embeddings"]},
                   {"name": "cooking", "prerequisites": []}], status="pending", origin="notes")
    assert Planner(lm).plan("ana", T0)["tasks"] == []  # pending topics are not used
    out = decide_topics(lm, ["embeddings", {"name": "vector search", "prerequisites": ["embeddings", "cooking"]}])
    assert out == {"approved": ["embeddings", "vector search"], "rejected": ["cooking"]}
    assert {t["name"]: t["prerequisites"] for t in lm.topics()} == {"embeddings": [], "vector search": ["embeddings"]}
    assert [t["name"] for t in lm.topics("rejected")] == ["cooking"]


def test_describe_plan():
    lm = model_with_map()
    text = describe_plan(Planner(lm).plan("ana", T0))
    assert "Learn embeddings" in text and "teach me about embeddings" in text
    assert "I don't know your topics yet" in describe_plan(Planner(LearnerModel(":memory:")).plan("x", T0))


def test_plan_and_curriculum_endpoints(monkeypatch):
    import api

    class FakeStudy:
        def __init__(self):
            self.learner = model_with_map()
            self.planner = Planner(self.learner)

    fake = FakeStudy()
    monkeypatch.setattr(api, "_study", fake)
    client = TestClient(api.app)
    tasks = client.get("/plan/ana?limit=1").json()["tasks"]
    assert [t["concept"] for t in tasks] == ["embeddings"]
    assert len(client.get("/curriculum").json()["topics"]) == 5
    r = client.post("/curriculum/topics", json={"name": "Embeddings", "prerequisites": ["reranking"]})
    assert r.status_code == 400  # would be a cycle
    r = client.post("/curriculum/topics", json={"name": "BM25", "prerequisites": ["chunking"]})
    assert r.json()["name"] == "bm25"
    fake.learner.add_topics([{"name": "hybrid search"}], status="pending")
    assert client.post("/curriculum/decide", json={"decision": True}).json()["approved"] == ["hybrid search"]
    assert client.get("/curriculum?status=bogus").status_code == 400


def test_tutor_prompt_names_missing_prerequisites():
    from rag.agents import tutor_messages

    msgs = tutor_messages("What is reranking?", [Document(page_content="x", metadata={})], [], prereqs=["retrieval"])
    assert "has not got these prerequisite topics yet: retrieval" in msgs[0].content
    assert "prerequisite" not in tutor_messages("Q?", [Document(page_content="x", metadata={})], [])[0].content
