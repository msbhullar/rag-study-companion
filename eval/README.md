# Evaluation harness

One command measures retrieval and answer quality, so every later change (chunking,
hybrid search, re-ranking, prompts, models) can be compared with a number.

```bash
python -m eval.run_eval                 # everything (answer metrics need OPENAI_API_KEY)
python -m eval.run_eval --skip-answers  # retrieval only: free, about 10 seconds
python -m eval.run_eval --store pg      # use the live pgvector DB instead of an in-memory index
python -m eval.run_eval --limit 20      # quick run on the first 20 questions
python -m eval.run_eval --label my-change   # saves eval/results/my-change.{json,md}
python -m eval.run_eval --grader llm --rewriter llm   # corrective RAG with the LLM grader
python -m eval.run_eval --pipelines baseline,crag     # answer metrics for both pipelines (default)
python -m eval.run_eval --web none      # corrective RAG answers without web search
python -m eval.run_eval --skip-crag     # Phase 1 metrics only
```

By default the two bundled PDFs are chunked with the same code as `ingest.py` and embedded
in memory, so no database is needed and the run always reflects the current chunking.

## Test set: `testset.jsonl`

One JSON object per line:

| field | meaning |
|---|---|
| `id` | `q001`... for answerable questions, `u001`... for unanswerable ones |
| `question` | what a student would ask |
| `reference_answer` | short correct answer, used by the correctness judge |
| `evidence` | exact quotes from the PDF that contain the answer (one per fact needed) |
| `type` | `factual`, `definition`, `numeric`, `reasoning`, `summary` or `unanswerable` |
| `answerable` | `false` for questions the documents cannot answer |
| `source`, `pages` | where the evidence is (filled in by `validate_testset.py --fix-locations`) |
| `reviewed` | `true` once a person has checked the row |

The 135 questions (125 answerable, 10 unanswerable) cover `sample.pdf` (37) and
`RAG_Study_Companion_Study_Material.pdf` (88).

Check the labels against the PDFs at any time:

```bash
python -m eval.validate_testset                 # fails if any evidence quote is not found
python -m eval.validate_testset --fix-locations # also rewrites source/pages
```

Quotes found in several unrelated places are reported as ambiguous. The 5 that remain are
facts the study guide genuinely repeats in two sections.

### Adding questions for your own PDFs

```bash
python -m eval.generate_testset my_notes.pdf --max-chunks 40 --out eval/candidates.jsonl
```

The LLM drafts a question, answer and evidence quote per chunk. Drafts whose quote is not
really in the chunk are dropped. Review `eval/candidates.jsonl`, fix or delete rows, set
`"reviewed": true`, append them to `testset.jsonl`, and run the validator.

## Metrics

### Retrieval (no LLM needed)

A retrieved passage is **relevant** if it contains one of the question's evidence quotes
(after normalising case, punctuation and ligatures; a quote cut by a chunk boundary still
counts if 60% of its words appear as one run).

| metric | meaning |
|---|---|
| hit rate | share of questions where at least one evidence quote was retrieved |
| recall | share of evidence quotes retrieved (matters for multi-part questions) |
| MRR | mean of 1 / rank of the first relevant passage |
| precision | share of retrieved passages that are relevant |
| passages, context chars | how much text is sent to the LLM (bigger windows make hits easier but cost tokens) |

It also reports plain top-k chunk retrieval at k = 1, 3, 5, 10 (hit@k, recall@k, MRR@k)
and a breakdown by question type.

### Answers (LLM judge, `JUDGE_MODEL`)

| metric | how |
|---|---|
| faithfulness | the judge splits the answer into claims and checks each against the retrieved context; supported / total |
| answer relevance | 1-5 rating rescaled to 0-1 |
| correctness | 1-5 agreement with the reference answer, rescaled to 0-1 |
| citation rate | share of answers that cite at least one valid passage number |
| false refusals | share of answerable questions where the system said it did not know |
| abstained when unanswerable | share of unanswerable questions where it correctly declined |

If the judge's reply cannot be parsed the metric is recorded as missing and left out of
the average, instead of being counted as 0.

### Corrective RAG (`rag/crag.py`)

The CRAG graph is run up to the point of generation for all 135 questions (no answer LLM and
no web calls, so this part is free with the heuristic grader).

| metric | meaning |
|---|---|
| CRAG retrieval row | hit rate, recall, MRR, precision on the notes passages that survive grading. An abstention counts as a miss, so this can only beat the baseline through the rewrite. |
| notes only / notes + web / fell back | where each question is routed, split into answerable and unanswerable |
| unanswerable: fell back | share of the 10 unanswerable questions graded *incorrect* (web search or abstain) |
| unanswerable: flagged as weak | graded *ambiguous* or *incorrect*: web search would be consulted |
| answerable: false fallback | answerable questions sent to web/abstain although the notes answer them |
| recall / specificity of the detector | treats "the first retrieval missed the evidence" as the positive class |
| rewrite rescued | answerable questions whose evidence was only found after the rewrite |
| evidence lost by passage filtering | the grader dropped the passage that held the answer |

With an OpenAI key the answer table gets a column per pipeline, plus
`abstained or used web when unanswerable`, `answerable answered with web`,
`web answers cited with links` and `web answers labelled as web`.

**About the heuristic grader's thresholds.** `upper` 0.50, `lower` 0.35 and `keep` 0.25
were picked by looking at the score distributions on this test set (answerable questions'
best passage is above 0.45 for 95% of them; 4 of the 10 unanswerable ones score below
0.2). There is no held-out split, so its numbers are optimistic. A fairer comparison is
the LLM grader, which uses fixed thresholds on 0/1/2 ratings. When you add your own
questions, re-check the thresholds with `GRADER_*_HEURISTIC` in `.env`.

## What changed from the old `evaluate.py`

* 5 questions → 135 labelled questions, plus unanswerable ones.
* The old script generated answers with the basic chain but judged them against context
  from the advanced retriever, so faithfulness was measured against text the model never saw.
  Now the judge sees exactly the context the answer was generated from.
* The old judge saw only the first 1,000 characters of context.
* Unparseable judge replies were scored 0.0, which pulled averages down at random.
* There were no retrieval metrics, so retrieval changes could not be measured without an LLM.
