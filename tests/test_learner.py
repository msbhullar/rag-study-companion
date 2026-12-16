import datetime as dt

import pytest

from rag.learner import LearnerModel, bkt_update, normalize_concept, sm2

T0 = dt.datetime(2026, 12, 1, 12, tzinfo=dt.timezone.utc)


def test_bkt_moves_towards_the_evidence():
    assert bkt_update(0.2, 1.0) > 0.5 > bkt_update(0.5, 0.0)
    assert bkt_update(0.2, 0.0) < bkt_update(0.2, 0.5) < bkt_update(0.2, 1.0)
    p = 0.2
    for _ in range(5):
        p = bkt_update(p, 1.0)
    assert p > 0.95


def test_sm2_schedule():
    reps, interval, ease = sm2(1.0, 0, 0.0, 2.5)
    assert (reps, interval) == (1, 1.0)
    reps, interval, ease = sm2(1.0, reps, interval, ease)
    assert (reps, interval) == (2, 6.0)
    reps, interval, ease2 = sm2(1.0, reps, interval, ease)
    assert interval == pytest.approx(6.0 * ease, abs=0.1)
    # a failed answer restarts the schedule and lowers the ease factor
    reps, interval, ease3 = sm2(0.0, reps, interval, ease2)
    assert (reps, interval) == (0, 1.0) and ease3 < ease2
    assert sm2(0.0, 0, 1.0, 1.3)[2] == 1.3  # ease never drops below 1.3


def test_record_due_and_summary():
    lm = LearnerModel(":memory:")
    s = lm.record("ana", "Sentence Window!", 1.0, now=T0)
    assert s.concept == normalize_concept("sentence window") == "sentence window"
    assert s.mastery > 0.2 and s.attempts == 1
    lm.record("ana", "reranking", 0.0, now=T0)
    assert lm.due("ana", T0) == []
    due = [c.concept for c in lm.due("ana", T0 + dt.timedelta(days=1, minutes=1))]
    assert set(due) == {"sentence window", "reranking"}
    summary = lm.summary("ana", T0)
    assert summary["weakest"][0] == "reranking"
    assert lm.summary("someone else")["concepts"] == []


def test_quiz_bank_and_review_item():
    lm = LearnerModel(":memory:")
    a, b = lm.add_items([{"concept": "BM25", "question": "Q1?", "reference_answer": "A1"},
                         {"concept": "BM25", "question": "Q2?", "reference_answer": "A2"}])
    assert lm.items() == [] and len(lm.items(status="pending")) == 2
    lm.set_item_status([a["id"], b["id"]], "approved")
    assert [i["question"] for i in lm.items("bm25")] == ["Q1?", "Q2?"]
    lm.record("ana", "bm25", 0.0, item_id=a["id"], now=T0)
    # due tomorrow; the unseen item comes first
    assert lm.next_review_item("ana", T0) is None
    assert lm.next_review_item("ana", T0 + dt.timedelta(days=2))["id"] == b["id"]


def test_persists_to_file(tmp_path):
    path = str(tmp_path / "learner.db")
    LearnerModel(path).record("ana", "x", 1.0)
    assert LearnerModel(path).state("ana", "x").attempts == 1


def test_sm2_interval_is_capped():
    reps, interval, ease = 0, 0.0, 2.5
    for _ in range(200):  # a long run of correct answers must not overflow the due date
        reps, interval, ease = sm2(1.0, reps, interval, ease)
    assert interval == 365


def test_massed_answers_do_not_stretch_the_schedule():
    lm = LearnerModel(":memory:")
    for i in range(5):  # five right answers in one session
        s = lm.record("ana", "x", 1.0, now=T0 + i * dt.timedelta(minutes=5))
    assert (s.reps, s.interval) == (1, 1.0) and s.attempts == 5 and s.mastery > 0.9
    s = lm.record("ana", "x", 1.0, now=T0 + dt.timedelta(days=1, hours=1))  # the spaced review counts
    assert (s.reps, s.interval) == (2, 6.0)
    s = lm.record("ana", "x", 0.0, now=T0 + dt.timedelta(days=2))  # a miss restarts it, even early
    assert (s.reps, s.interval) == (0, 1.0)
