# eval/check_regression.py
# Fails (exit code 1) when a saved evaluation run drops below the floors in eval/thresholds.json.
# CI runs it after `python -m eval.run_eval --skip-answers`, so a change that makes retrieval
# worse cannot be merged without someone noticing.
#
#   python -m eval.check_regression eval/results/ci.json
#   python -m eval.check_regression eval/results/ci.json --thresholds eval/thresholds.json
#
# thresholds.json maps a section of the results file to the minimum value of each metric:
#   {"retrieval": {"auto": {"hit rate": 0.92}}, "crag_retrieval": {"hit rate": 0.90}}
# Sections and metrics are looked up by the same names run_eval.py saves.

import argparse
import json
import sys


def _walk(floors, results, path=()):
    """Yield (path, floor, actual) for every leaf in the floors tree."""
    for key, floor in floors.items():
        if key.startswith("_"):  # comments
            continue
        actual = results.get(key) if isinstance(results, dict) else None
        if isinstance(floor, dict):
            yield from _walk(floor, actual or {}, path + (key,))
        else:
            yield path + (key,), float(floor), actual


def check(results: dict, floors: dict) -> list[tuple[str, float, float | None, bool]]:
    rows = []
    for path, floor, actual in _walk(floors, results):
        ok = isinstance(actual, (int, float)) and actual >= floor
        rows.append((" / ".join(path), floor, actual, ok))
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Compare an evaluation run with the regression floors")
    ap.add_argument("results", help="JSON file written by eval.run_eval")
    ap.add_argument("--thresholds", default="eval/thresholds.json")
    args = ap.parse_args(argv)

    with open(args.results) as f:
        results = json.load(f)
    with open(args.thresholds) as f:
        floors = json.load(f)

    rows = check(results, floors)
    width = max(len(r[0]) for r in rows)
    print(f"{'metric'.ljust(width)}  floor   actual  status")
    for name, floor, actual, ok in rows:
        shown = f"{actual:.3f}" if isinstance(actual, (int, float)) else "missing"
        print(f"{name.ljust(width)}  {floor:.3f}  {shown:>7}  {'ok' if ok else 'FAIL'}")

    failed = [r for r in rows if not r[3]]
    if failed:
        print(f"\n{len(failed)} metric(s) below the floor. If the drop is intended, "
              "update eval/thresholds.json in the same pull request and say why.")
        return 1
    print(f"\nAll {len(rows)} metrics at or above their floors.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
