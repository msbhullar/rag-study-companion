# eval/simulate_planner.py
# Does the study planner (rag/planner.py) help students learn more than the Phase 3 behaviour?
# A simulation with no API calls and no notes: a few seconds on a laptop.
#
#   python -m eval.simulate_planner                     # 200 students, 30 days, 6 questions a day
#   python -m eval.simulate_planner --students 50 --days 14
#   python -m eval.simulate_planner --label planner-sim  # saves eval/results/planner-sim.{json,md}
#
# Simulated students. A 12-topic map of the RAG course in the notes, with prerequisites (TOPICS below).
# Each student has a hidden memory of each topic, which the app never sees:
#   known, stability S (days), last practice time; P(recall at time t) = exp(-(t - last) / S).
# Each study step is one quiz question on one topic (with the tutor's help when it goes wrong):
#   answer   recalled -> correct with p 0.9 (slips); not recalled -> correct with p 0.15 (guesses).
#   memory   recalled -> S grows, more when the topic was nearly forgotten (spacing effect).
#            not recalled -> the student learns it (again) with p 0.35 x speed (0.6 when relearning),
#            but only p 0.05 x speed when they do not currently remember all of its prerequisites.
#   speed    each student's learning speed, uniform 0.6-1.4.
# The app only sees the graded answers. They go into the real learner model (BKT + SM-2, SQLite in
# memory), exactly as in study mode, and each policy picks the next topic from what the app can see:
#   planner          rag/planner.py's first task (due reviews, missing prerequisites, weak topics, new
#                    topics that are unlocked, then optional refreshes), with the approved topic map.
#   phase3 (random)  what a plain "quiz me" did before: the most overdue review, else the weakest topic
#                    started and not mastered, else the student picks a new topic at random.
#   phase3 (syllabus) the same, but the student picks new topics in syllabus order (a careful student).
#   syllabus         topics in syllabus order, each until the learner model says mastered; no reviews.
#   random           a random topic each time.
# Every policy sees the same students (same speeds and random draws, per student seed).
# Reported, at the end of day 7, 14 and the last day, morning before studying:
#   retained   expected share of the topics the student would answer from memory right now (mean recall)
#   learned    share of topics the student has learned at least once
#   wasted     share of questions on a topic whose prerequisites the student did not remember, and
#              which they could not recall (practice with little chance of learning anything)
# with 95% confidence intervals over students, and the planner's paired gain over each baseline.

import argparse
import datetime as dt
import json
import math
import os
import random
import statistics

from rag.learner import MASTERED, LearnerModel
from rag.planner import Planner

TOPICS = {  # topic -> prerequisites, in syllabus order
    "embeddings": [],
    "chunking": [],
    "vector similarity": ["embeddings"],
    "vector databases": ["vector similarity"],
    "retrieval": ["chunking", "vector databases"],
    "bm25": ["chunking"],
    "hybrid retrieval": ["retrieval", "bm25"],
    "reranking": ["retrieval"],
    "prompting with context": ["retrieval"],
    "conversational memory": ["prompting with context"],
    "corrective rag": ["reranking", "prompting with context"],
    "rag evaluation": ["prompting with context"],
}
SYLLABUS = list(TOPICS)
T0 = dt.datetime(2027, 1, 4, tzinfo=dt.timezone.utc)
START, GAP = 0.4, 0.007  # study at ~10am, one question every ~10 minutes


class Student:
    def __init__(self, seed: int):
        self.rng = random.Random(seed)
        self.speed = self.rng.uniform(0.6, 1.4)
        self.known = {t: False for t in TOPICS}
        self.ever = {t: False for t in TOPICS}
        self.S = {t: 0.0 for t in TOPICS}
        self.last = {t: 0.0 for t in TOPICS}

    def recall(self, topic: str, t: float) -> float:
        return math.exp(-(t - self.last[topic]) / self.S[topic]) if self.known[topic] else 0.0

    def ready(self, topic: str, t: float) -> bool:
        return all(self.recall(p, t) >= 0.5 for p in TOPICS[topic])

    def attempt(self, topic: str, t: float) -> tuple[float, bool]:
        """-> (score, wasted)"""
        r = self.recall(topic, t)
        recalled = self.rng.random() < r
        correct = self.rng.random() < (0.9 if recalled else 0.15)
        ready = self.ready(topic, t)
        if recalled:
            self.S[topic] *= 1.2 + 1.5 * (1 - r)  # spacing effect: bigger gain when nearly forgotten
            self.last[topic] = t
        else:
            p = (0.6 if self.ever[topic] else 0.35) * self.speed * (1 if ready else 0.05 / 0.35)
            if self.rng.random() < p:
                self.S[topic] = max(2.0, self.S[topic] * 0.6) if self.ever[topic] else 2.0
                self.known[topic] = self.ever[topic] = True
                self.last[topic] = t
        return (1.0 if correct else 0.0), (not recalled and not ready)

    def snapshot(self, t: float) -> dict:
        return {"retained": statistics.mean(self.recall(x, t) for x in TOPICS),
                "learned": statistics.mean(self.ever.values())}


# ---------------------------------------------------------------- policies (see what the app can see only)

def when(t: float) -> dt.datetime:
    return T0 + dt.timedelta(days=t)


def pick_planner(lm, planner, rng, t):
    task = planner.next_task("s", when(t))
    return task["concept"] if task else rng.choice(SYLLABUS)


def pick_phase3(lm, rng, t, order):
    due = lm.due("s", when(t))
    if due:
        return due[0].concept
    weakest = [c.concept for c in lm.concepts("s") if c.mastery < MASTERED]
    if weakest:
        return weakest[0]
    seen = {c.concept for c in lm.concepts("s")}
    new = [x for x in SYLLABUS if x not in seen]
    if not new:
        return rng.choice(SYLLABUS)
    return new[0] if order == "syllabus" else rng.choice(new)


def pick_syllabus(lm, rng, t):
    for x in SYLLABUS:
        if lm.state("s", x).mastery < MASTERED:
            return x
    return rng.choice(SYLLABUS)


POLICIES = {
    "planner": lambda lm, pl, rng, t: pick_planner(lm, pl, rng, t),
    "phase3 (random)": lambda lm, pl, rng, t: pick_phase3(lm, rng, t, "random"),
    "phase3 (syllabus)": lambda lm, pl, rng, t: pick_phase3(lm, rng, t, "syllabus"),
    "syllabus": lambda lm, pl, rng, t: pick_syllabus(lm, rng, t),
    "random": lambda lm, pl, rng, t: rng.choice(SYLLABUS),
}


def run(policy: str, seed: int, days: int, per_day: int, checkpoints: list[int]) -> dict:
    student = Student(seed)
    rng = random.Random(seed + 10_000)  # the policy's own randomness
    lm = LearnerModel(":memory:")
    lm.add_topics([{"name": k, "prerequisites": v} for k, v in TOPICS.items()])
    planner = Planner(lm)
    out, wasted, n = {}, 0, 0
    for day in range(days):
        if day in checkpoints:
            out[day] = student.snapshot(day + START - 0.01)
        for k in range(per_day):
            t = day + START + k * GAP
            topic = POLICIES[policy](lm, planner, rng, t)
            score, w = student.attempt(topic, t)
            wasted += w
            n += 1
            lm.record("s", topic, score, now=when(t))
    out[days] = student.snapshot(days + START - 0.01)
    return {"snapshots": out, "wasted": wasted / n}


def ci(xs: list[float]) -> tuple[float, float]:
    m = statistics.mean(xs)
    return m, (1.96 * statistics.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--students", type=int, default=200)
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--per-day", type=int, default=6)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--label", default=None)
    args = ap.parse_args()
    checkpoints = [d for d in (7, 14) if d < args.days]
    seeds = [args.seed * 1000 + i for i in range(args.students)]
    results = {p: [run(p, s, args.days, args.per_day, checkpoints) for s in seeds] for p in POLICIES}

    days = checkpoints + [args.days]
    summary = {}
    for p, runs in results.items():
        summary[p] = {"wasted": ci([r["wasted"] for r in runs])}
        for d in days:
            for m in ("retained", "learned"):
                summary[p][f"{m}@{d}"] = ci([r["snapshots"][d][m] for r in runs])
    gains = {}
    for p in POLICIES:
        if p == "planner":
            continue
        diff = [a["snapshots"][args.days]["retained"] - b["snapshots"][args.days]["retained"]
                for a, b in zip(results["planner"], results[p])]
        gains[p] = {"retained_gain": ci(diff), "planner_better": sum(d > 0 for d in diff) / len(diff)}

    def f(v):
        return f"{v[0]:.1%} ± {v[1]:.1%}"

    header = ["policy"] + [f"retained day {d}" for d in days] + [f"learned day {args.days}", "wasted questions"]
    rows = [[p] + [f(s[f"retained@{d}"]) for d in days] + [f(s[f"learned@{args.days}"]), f(s["wasted"])]
            for p, s in summary.items()]
    lines = [f"# Study planner simulation ({args.students} students, {args.days} days, {args.per_day} questions a day)",
             "", "Generated by `python -m eval.simulate_planner` (no API calls). See the file header for the model.", "",
             "| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|",
             *["| " + " | ".join(r) + " |" for r in rows], "",
             f"Planner vs each baseline, retained on day {args.days} (the same simulated students under each policy):", "",
             "| baseline | planner gain | students better off with the planner |", "|---|---|---|",
             *[f"| {p} | {g['retained_gain'][0]:+.1%} ± {g['retained_gain'][1]:.1%} | {g['planner_better']:.0%} |"
               for p, g in gains.items()]]
    md = "\n".join(lines)
    print(md)
    if args.label:
        os.makedirs("eval/results", exist_ok=True)
        with open(f"eval/results/{args.label}.json", "w") as fh:
            json.dump({"args": vars(args), "summary": summary, "gains": gains, "topics": TOPICS,
                       "run_at": dt.datetime.now().isoformat(timespec="seconds")}, fh, indent=2)
        with open(f"eval/results/{args.label}.md", "w") as fh:
            fh.write(md + "\n")


if __name__ == "__main__":
    main()
