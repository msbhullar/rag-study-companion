# Evaluation

Every number in the [README](../README.md) comes from a saved run in `eval/results/`. This page has the full tables, how they were made and what they do and don't show.


```bash
python -m eval.run_eval                 # retrieval + answer metrics (answer metrics need OPENAI_API_KEY)
python -m eval.run_eval --skip-answers  # retrieval metrics only: no API calls, no database
python -m eval.run_eval --store pg      # evaluate against the live pgvector database
python -m eval.run_eval --hybrid off --reranker none   # plain vector search, for before/after comparisons
```

The test set (`eval/testset.jsonl`) has 135 questions written from the two bundled PDFs: 125 answerable questions, each labelled with exact evidence quotes, the file and the pages, plus 10 questions the documents cannot answer. A retrieved passage counts as relevant when it contains an evidence quote, so the labels stay valid when chunking changes. See [eval/README.md](../eval/README.md) for the metrics and how to add questions.

## Retrieval baseline (Phase 1)

(`eval/results/baseline.md`, all-MiniLM-L6-v2, chunk size 512 characters, overlap 50):

| strategy        | hit rate | recall | MRR   | precision | passages | context chars |
|-----------------|----------|--------|-------|-----------|----------|---------------|
| basic (top 4)   | 0.880    | 0.876  | 0.687 | 0.228     | 4.0      | 1589          |
| sentence_window | 0.944    | 0.944  | 0.863 | 0.443     | 2.5      | 3560          |
| auto_merging    | 0.920    | 0.916  | 0.779 | 0.225     | 4.6      | 2330          |
| auto (router)   | 0.944    | 0.944  | 0.863 | 0.441     | 2.5      | 3555          |

## Corrective RAG vs baseline

(`eval/results/crag-heuristic.md`, free heuristic grader, keyword rewriter, no web calls):

| pipeline | hit rate | recall | MRR | precision | passages | context chars |
|---|---|---|---|---|---|---|
| baseline (auto) | 0.944 | 0.944 | 0.863 | 0.441 | 2.5 | 3555 |
| corrective RAG | 0.936 | 0.936 | 0.861 | 0.507 | 2.3 | 3337 |

| routing on the test set | baseline | corrective RAG |
|---|---|---|
| unanswerable questions that fall back (web or abstain) before generation | 0 / 10 | 5 / 10 |
| unanswerable questions flagged as weak (would trigger web search) | 0 / 10 | 8 / 10 |
| answerable questions wrongly sent to fallback | 0 / 125 | 2 / 125 |

Grading drops off-topic passages, so precision rises 15% with 6% less text sent to the model, at the cost of one answerable question (q001) being graded too low. The heuristic grader's three thresholds were tuned on this same test set, so these numbers are optimistic; the LLM grader (`--grader llm`) has no tuned thresholds. The near-miss unanswerable questions ("What is the Module 7 assignment about?" when the notes cover Module 6) are what a keyword heuristic cannot catch, which is why the LLM grader is the default when a key is set.

## Answer quality, baseline vs corrective RAG

(`eval/results/baseline-answers.md`, all 135 questions, `gpt-5.6-terra` answering and judging, LLM grader and rewriter, no web search):

| answer metric | baseline | corrective RAG |
|---|---|---|
| faithfulness | 0.992 | 0.985 |
| answer relevance | 0.984 | 1.000 |
| correctness | 0.964 | 0.986 |
| citation rate | 1.000 | 1.000 |
| false refusals (answerable) | 0.016 | 0.008 |
| abstained when unanswerable | 1.000 | 1.000 |

With the LLM grader, corrective RAG keeps the same hit rate (0.944) while precision rises from 0.441 to 0.696 with 28% less context, it never sends an answerable question to the fallback (0 / 125), and it flags all 10 unanswerable questions as weak (8 / 10 abstain before generation). Three CRAG answers (q114, q116, q117) failed with a transient connection error and are left out of its averages. The newer model already abstains on all unanswerable questions in the baseline too, so the abstention gain from Phase 2 shows up in routing (no wasted generation, web fallback when enabled) rather than in the final answers. Web metrics need `TAVILY_API_KEY`.

## Hybrid search + re-ranking

(`eval/results/before-hybrid.md` vs `eval/results/after-hybrid-rerank.md`, all 135 questions, `gpt-5.6-terra` answering and judging, LLM grader and rewriter, no web search):

| retrieval (125 answerable, router `auto`) | vector only | + BM25 hybrid (RRF) | + cross-encoder re-rank only | hybrid + re-rank |
|---|---|---|---|---|
| hit rate | 0.944 | 0.984 | 0.992 | **0.992** |
| MRR | 0.860 | 0.914 | 0.945 | **0.937** |
| precision | 0.439 | 0.459 | 0.477 | **0.473** |
| hit@1 (plain top-k) | 0.560 | 0.632 | 0.792 | **0.776** |
| hit@10 (plain top-k) | 0.960 | 0.992 | 0.968 | **0.976** |

| answers | before (vector) | after (hybrid + re-rank) |
|---|---|---|
| baseline correctness | 0.970 | **0.990** |
| baseline faithfulness | 0.988 | **1.000** |
| baseline false refusals | 0.016 | **0.008** |
| corrective RAG correctness | 0.978 | **0.984** |
| corrective RAG hit rate (passages kept after grading) | 0.968 | **0.984** |
| corrective RAG precision | 0.712 | 0.675 |
| abstained when unanswerable | 1.000 | 1.000 |

Hybrid + re-rank finds the evidence for 6 of the 7 questions plain vector search missed (only q084 is still missed; BM25 matches exact terms such as module names and acronyms), and the re-ranker moves the right chunk to rank 1 far more often (hit@1 0.560 → 0.776). The re-ranker does most of the work: on this test set re-ranking alone ties hybrid + re-rank on hit rate and is slightly ahead on MRR (one or two questions), while BM25 adds recall deeper in the list (hit@10 0.968 → 0.976). Corrective RAG now keeps slightly more passages per question (1.70 → 1.81), so its precision drops a little while its hit rate rises; one answerable question is now sent to the fallback (was 0). Answer metrics come from one run each, so differences of about 0.01 are within judge noise. Retrieval takes about 135 ms per question with re-ranking vs 14 ms without (20 candidates, laptop CPU).

## Study agents

(`python -m eval.run_study_eval`, see the header of `eval/run_study_eval.py` for how each metric is built):

54 conceptual questions (reasoning, definition, summary), `gpt-5.6-terra` for agents and judge (`eval/results/phase3-study-agents.md`):

| grader vs labelled answers | agreement | sent to a person |
|---|---|---|
| correct (the reference) | 1.000 | 0.000 |
| partial (first half of the reference) | 0.940 | 0.900 |
| near miss (a different fact from the same lecture) | 0.870 | 0.111 |
| wrong (an unrelated answer) | 1.000 | 0.000 |
| vague non-answer | 1.000 | 0.000 |
| **all 266** | **0.962** | **0.192** |

The model reported confidence below 0.7 on **none** of its grades, including the ones it got wrong, so a confidence threshold alone never triggered human review. Its mistakes cluster on partial credit, so grades of 0.5 or 0.75 (where SM-2 decides pass vs restart) also go to a person (`GRADE_REVIEW_BAND`). With both signals, 19% of grades are reviewed, they catch 60% of the grader's errors, and agreement on the grades accepted automatically is 0.981.

| quiz generator (15 topics, 3 items each) | value |
|---|---|
| groundedness (reference answer supported by its passage) | 1.000 |
| self-consistency (grader gives the reference full marks) | 1.000 |
| duplicate questions | 0 |

| tutor | Socratic | explain |
|---|---|---|
| faithfulness | 0.991 | 0.956 |
| citation rate | 1.000 | 1.000 |
| ends with a question | 1.000 | 1.000 |
| gives away the answer (0 = none, 1 = all) | **0.583** | 0.972 |
| words | 50 | 74 |

The first Socratic prompt gave the whole answer away (1.0 on a smoke run); two prompt revisions brought it to 0.583 while staying faithful. Short "what is X" definitions are where it still leaks most.

## Reviewer agent

(`python -m eval.run_study_eval --only reviewer`, same 54 questions, reviewer on the same model as the agents, `eval/results/phase3-reviewer.md`):

| reviewer on Socratic tutor replies | before review | after review |
|---|---|---|
| faithfulness to the passages | 0.966 | **1.000** |
| gives away the answer (0-1) | 0.620 | **0.481** |
| on the 30% of replies it sent back: give-away | 0.766 | **0.297** |
| replies with an injected unsupported claim that it flagged | | 1.000 |
| replies still failing after one revision (flagged for a person) | | 0.000 |

| reviewer on quiz items (faults injected on purpose, 45 each) | flagged |
|---|---|
| clean items (false alarms) | 0.044 |
| wrong key (another topic's reference answer) | 0.956 |
| unanswerable (another topic's question against this passage) | 0.867 |

On grades the reviewer scores the labelled answers slightly better than the grader (0.974 vs 0.962 agreement, 0.926 vs 0.870 on near misses), but it changed no outcome: it sent 3.8% of grades back, every regrade then agreed with it, and the few remaining errors are near misses that both the grader and the reviewer scored as fully correct. Those are the same model's blind spot, so a reviewer on the same model cannot catch them; `REVIEWER_MODEL` can point it at a different model. The partial-credit rule (`GRADE_REVIEW_BAND`) still does the work for grades (19% to a person, half of the errors caught), and the reviewer adds no extra load on people.

| learner model, 300 simulated students (no API calls) | Brier ↓ | AUC |
|---|---|---|
| BKT mastery | 0.161 | 0.794 |
| running average | 0.215 | 0.754 |

## Study planner

(`python -m eval.simulate_planner`, no API calls, about 20 seconds; the model is in the file header, results in `eval/results/planner-sim.md`). 200 simulated students with hidden memories that are learned (only once the prerequisites are remembered) and forgotten over time, a 12-topic RAG course with prerequisites, 6 questions a day for 30 days. Each policy chooses the next topic from what the app can see (the real learner model):

| policy | retained day 7 | retained day 14 | retained day 30 | learned day 30 | wasted questions |
|---|---|---|---|---|---|
| planner | 32.3% | 53.3% | **90.0%** | 99.5% | 6.0% |
| Phase 3 "quiz me", student picks new topics at random | 14.3% | 27.1% | 59.4% | 75.4% | 54.4% |
| Phase 3 "quiz me", student picks new topics in syllabus order | 33.3% | 54.7% | 87.8% | 99.4% | 4.6% |
| syllabus order, no reviews | 14.7% | 13.6% | 29.3% | 86.9% | 61.6% |
| random topic | 14.4% | 26.2% | 53.4% | 79.2% | 49.5% |

*Retained*: expected share of topics the student would answer from memory (± about 1-3 points, 95% CI). *Wasted*: questions on a topic whose prerequisites the student did not remember. The planner gets students to the same place as a careful student who already knows the right order (about 1 point behind in the first two weeks, +2.2 ± 1.1 points by day 30), and far ahead of one who does not (+30.6 ± 2.8 points, 98% of students better off), because it knows the prerequisites and keeps reviews coming. It is a simulation with assumed parameters, not a study with real students.


## Continuous integration

`.github/workflows/ci.yml` runs on every pull request and push to `main`:

| job | what it checks |
|---|---|
| Unit tests | `pytest` and `python -m eval.validate_testset` (every evidence quote is still in the PDFs) |
| Retrieval eval (pgvector) | Starts Postgres + pgvector as a service, ingests the PDFs with `ingest.py`, runs `python -m eval.run_eval --store pg --skip-answers` (retrieval metrics and corrective-RAG routing with the heuristic grader, no API key needed) and fails if any metric drops below the floors in `eval/thresholds.json` (`python -m eval.check_regression`). The results table is posted as the job summary and uploaded as an artifact |
| Frontend | `npm ci`, `npm run lint`, `npm run build` |
| Docker images | Builds the `api` and `web` images; pushes them to GHCR from `main` only |
| Answer eval (manual) | Run the workflow by hand with **answers** ticked to get LLM-judged answer metrics. Needs an `OPENAI_API_KEY` repository secret and costs API credits |

If a change lowers a metric on purpose (for example a smaller context for a large precision gain),
update `eval/thresholds.json` in the same pull request and say why. Raise the floors when retrieval improves.

---

