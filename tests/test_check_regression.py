import json

from eval.check_regression import check, main

RESULTS = {
    "retrieval": {"auto": {"hit rate": 0.944, "MRR": 0.863}},
    "crag_retrieval": {"hit rate": 0.936},
}


def test_passes_when_every_metric_meets_its_floor():
    rows = check(RESULTS, {"retrieval": {"auto": {"hit rate": 0.92, "MRR": 0.863}}})
    assert [r[3] for r in rows] == [True, True]


def test_fails_on_a_drop_or_a_missing_metric():
    floors = {"retrieval": {"auto": {"hit rate": 0.95}, "hybrid": {"MRR": 0.5}}, "_comment": "ignored"}
    rows = {r[0]: r for r in check(RESULTS, floors)}
    assert rows["retrieval / auto / hit rate"][3] is False
    assert rows["retrieval / hybrid / MRR"][2] is None and rows["retrieval / hybrid / MRR"][3] is False
    assert len(rows) == 2


def test_exit_code(tmp_path):
    res, thr = tmp_path / "r.json", tmp_path / "t.json"
    res.write_text(json.dumps(RESULTS))
    thr.write_text(json.dumps({"crag_retrieval": {"hit rate": 0.9}}))
    assert main([str(res), "--thresholds", str(thr)]) == 0
    thr.write_text(json.dumps({"crag_retrieval": {"hit rate": 0.99}}))
    assert main([str(res), "--thresholds", str(thr)]) == 1
