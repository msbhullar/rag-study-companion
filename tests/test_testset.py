from eval.validate_testset import load_jsonl


def test_testset_is_well_formed():
    rows = load_jsonl("eval/testset.jsonl")
    assert len(rows) >= 100
    assert len({r["id"] for r in rows}) == len(rows)
    for r in rows:
        assert r["question"] and r["reference_answer"]
        if r["answerable"]:
            assert r["evidence"] and r["source"] and r["pages"]
