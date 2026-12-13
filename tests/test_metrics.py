from eval.metrics import contains_evidence, evidence_coverage, retrieval_scores


def test_exact_and_normalised_match():
    assert contains_evidence("ReLU (Rectified Linear Unit)", "2. ReLU (Rectiﬁed   Linear\nUnit) keeps positives")
    assert not contains_evidence("gradient descent", "nothing relevant here")


def test_quote_cut_by_chunk_boundary_still_counts():
    quote = "the output is still a linear function of the input"
    assert evidence_coverage(quote, "even if you stack 10 layers, the output is still a linear function") >= 0.6


def test_retrieval_scores():
    ev = ["alpha beta gamma", "delta epsilon zeta"]
    passages = ["nothing", "alpha beta gamma here", "more delta epsilon zeta"]
    s = retrieval_scores(ev, passages)
    assert s == {"hit": 1.0, "recall": 1.0, "mrr": 0.5, "precision": 2 / 3}
    s = retrieval_scores(ev, ["nothing"])
    assert s["hit"] == 0.0 and s["mrr"] == 0.0
