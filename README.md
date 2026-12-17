# RAG Study Companion

[![CI](https://github.com/msbhullar/rag-study-companion/actions/workflows/ci.yml/badge.svg)](https://github.com/msbhullar/rag-study-companion/actions/workflows/ci.yml)

An AI-powered study assistant that lets you upload PDF study materials and ask natural language questions about them. Built with a production-grade RAG (Retrieval-Augmented Generation) pipeline featuring advanced retrieval strategies, conversational memory, pipeline orchestration, and a real-time chat interface.

---

## Features

- **PDF ingestion** — Upload any PDF and have it chunked, embedded, and stored automatically
- **Semantic search** — Questions are matched against your documents using vector similarity
- **Advanced retrieval** — Sentence-window and auto-merging retrieval strategies with a query router that picks the right one per question
- **Hybrid search + re-ranking** — BM25 keyword search and vector search fused with reciprocal rank fusion, then re-ranked by a cross-encoder before the sentence window is expanded
- **Conversational memory** — The web app and CLI remember the last 3 exchanges; follow-up questions ("what are examples of it?") are rewritten into standalone questions before retrieval
- **Citations** — Answers cite their sources as [1], [2] and the UI lists the file and page for each citation
- **Corrective RAG** — A LangGraph graph grades every retrieved passage, drops weak ones, rewrites the query and retries when the notes don't cover the question, then falls back to web search or says it doesn't know instead of guessing
- **Optional web search** — Swappable provider (Tavily by default, set with `.env`). Web answers cite clickable links as [W1], [W2] and are labelled as not coming from your notes. Without a key the app simply abstains
- **Human approval hook** — With `WEB_APPROVAL=interrupt` the graph pauses (LangGraph `interrupt()`) and the student chooses whether to trust the web sources before they are used
- **Study mode (Phase 3)** — A LangGraph supervisor routes each message to a Socratic **tutor**, a **quiz generator** or a **grader**, all reading your notes through corrective RAG. A fourth **reviewer (critic)** agent checks the others' work (grounded tutor replies, answerable quiz items with a correct key, grades consistent with the rubric) and sends it back or flags it for a person. New quiz items and low-confidence or disputed grades pause for a person (`interrupt()`), and a learner model tracks mastery per concept (Bayesian Knowledge Tracing) and schedules reviews (SM-2 spaced repetition)
- **Pipeline orchestration** — Dagster-powered ingestion pipeline with a visual UI and run history
- **Evaluation harness** — 135-question labelled test set, retrieval metrics (hit rate, recall@k, MRR, precision) and LLM-as-judge answer metrics (faithfulness, relevance, correctness, abstention) in one command
- **Streaming chat UI** — Next.js frontend that renders the answer token by token as the backend streams it

---

## Tech Stack

| Layer | Technology |
|---|---|
| LLM | OpenAI chat model, set with `OPENAI_MODEL` (default `gpt-5.6-terra`; GPT-3.5-turbo was retired by OpenAI on 2026-10-23) |
| Embeddings | sentence-transformers/all-MiniLM-L6-v2 (HuggingFace) |
| Vector Store | pgvector (PostgreSQL) via `langchain-postgres` |
| RAG Framework | LangChain |
| Agent graph | LangGraph (corrective RAG, human-in-the-loop interrupts) |
| Web search (optional) | Tavily, behind a small provider interface |
| Pipeline Orchestration | Dagster |
| Backend API | FastAPI + Uvicorn |
| Frontend | Next.js 16 + React 19 + Tailwind CSS 4 |
| Containers | Docker + Docker Compose (`pgvector/pgvector`, API and web images) |
| CI/CD | GitHub Actions (tests, retrieval regression gate on pgvector, image builds to GHCR) |
| Testing | pytest |

---

## Project Structure

```
rag-study-companion/
├── rag/                       # Core library used by every entry point
│   ├── config.py              # Settings from .env, cached embedding model, LLM factory
│   ├── chunking.py            # PDF loading and chunking with source/page/chunk_index metadata
│   ├── store.py               # pgvector store + in-memory store (same interface)
│   ├── retrieval.py           # Basic, sentence-window, auto-merging retrieval + query router
│   ├── hybrid.py              # BM25 + vector hybrid search (RRF) and cross-encoder re-ranking
│   ├── generation.py          # Question condensing, cited prompts, answer + streaming (baseline or crag)
│   ├── crag.py                # Corrective RAG LangGraph graph + runner (stream, interrupt, resume)
│   ├── study.py               # Study mode: supervisor graph routing to tutor / quiz / grader + runner
│   ├── reviewer.py            # Reviewer (critic) agent: checks tutor replies, quiz items and grades
│   ├── agents.py              # Tutor (Socratic / explain), quiz generator and answer grader
│   ├── learner.py             # Learner model: BKT mastery, SM-2 review schedule, quiz bank, topic map (SQLite)
│   ├── planner.py             # Study planner agent: what to study today (reviews, prerequisites, weak and new topics)
│   ├── grader.py              # Retrieval grader: LLM or heuristic, correct / ambiguous / incorrect
│   ├── rewrite.py             # Query rewriting for the retry and the web search
│   └── web_search.py          # Optional web search providers (Tavily) behind one interface
├── ingest.py                  # Ingest PDFs into pgvector (re-ingesting a file replaces it)
├── retriever.py               # Basic retrieval demo
├── advanced_retriever.py      # Sentence-window / auto-merging demo
├── chain.py                   # Minimal LCEL chain (basic retrieval -> prompt -> LLM)
├── memory_chain.py            # CLI chat with memory and citations
├── main.py                    # CLI entry point (runs memory_chain)
├── api.py                     # FastAPI backend: /ask, /ask/resume, /ask/sync, /study, /study/resume, /learner, /plan, /curriculum, /quiz/items, /upload
├── pipeline.py                # Dagster pipeline with 3 assets
├── evaluate.py                # Shortcut for `python -m eval.run_eval`
├── eval/
│   ├── testset.jsonl          # 135 labelled questions (human-reviewable)
│   ├── run_eval.py            # Runs all metrics and prints tables
│   ├── run_study_eval.py      # Study agents: grader agreement, quiz groundedness, tutor, learner model
│   ├── simulate_planner.py    # Study planner vs Phase 3 behaviour on simulated students (no API calls)
│   ├── metrics.py             # Retrieval metrics
│   ├── judge.py               # LLM-as-judge answer metrics
│   ├── validate_testset.py    # Checks every evidence quote against the PDFs
│   ├── check_regression.py    # CI gate: fails if a run drops below eval/thresholds.json
│   ├── thresholds.json        # Minimum retrieval scores CI accepts
│   ├── generate_testset.py    # Drafts new questions from your own PDFs for review
│   └── results/               # Saved runs (baseline.md = Phase 1, crag-heuristic.md = corrective RAG)
├── tests/                     # pytest unit tests (no database or API key needed)
├── frontend/                  # Next.js UI: Q&A chat (app/page.tsx) and study mode (app/study/page.tsx)
├── .github/workflows/ci.yml   # CI: tests, retrieval eval on pgvector, frontend build, Docker images
├── Dockerfile                 # API image (frontend/Dockerfile for the web image)
├── docker-compose.yml         # db + api + web (+ one-off ingest)
├── .env.example               # Copy to .env
└── requirements.txt
```

---

## Architecture

```
User question (+ last 3 exchanges from the UI)
     │
     ▼
Question condenser (LLM) ── rewrites follow-ups into standalone questions
     │
     ▼
Query Router ──────────────────────────────────┐
     │                                         │
     ▼ (factual / default)          ▼ (broad / summary)
Sentence-Window               Auto-Merging
Retriever                     Retriever
(hit chunks ± 1 neighbour)    (merge hits from the same page)
     │                             │
     └──────────┬──────────────────┘
                ▼
   Hybrid search: vector top 20 + BM25 top 20 ─► reciprocal rank fusion
                │
                ▼
   Cross-encoder re-ranker ─► top k chunks (then windows / merges as above)
                │
                ▼
         pgvector DB (embeddings + source/page/chunk_index metadata)
                │
                ▼
   Numbered passages [1] [2] ... with file and page
                │
                ▼
     Chat history + passages → LLM (cites [n])
                │
                ▼
   FastAPI streams NDJSON events: sources → tokens → done
                │
                ▼
     Next.js chat (streamed answer + cited sources)
```

### Corrective RAG graph (`rag/crag.py`)

```
condense ─► retrieve ─► grade ──correct──────────────────────────────► compose ─► generate
               ▲          │                                               ▲
               │          ├─weak, retry left─► rewrite ─┐                 │
               └──────────┼─────────────────────────────┘                 │
                          └─weak, no retry left─► web_search ─► approve_web┘
                                                  (optional)    (auto / interrupt / deny)
```

* **grade** scores every passage 0-1 for how well it answers the question and gives a verdict, following the CRAG paper ([Yan et al., 2024](https://arxiv.org/abs/2401.15884)): *correct* if any passage clearly answers it, *incorrect* if none is on topic, *ambiguous* in between. Passages below a cut-off are dropped before the prompt ("knowledge refinement"). The grader is the chat model when `OPENAI_API_KEY` is set, otherwise a free heuristic (cosine score + key-term coverage).
* **rewrite** turns the question into a better search query (LLM, or key terms without a key), retrieves again and grades the merged results.
* **web_search** runs only if the notes are still weak and a provider is configured. *Incorrect* → answer from the web only, prefixed with "Not from your notes". *Ambiguous* → the kept notes plus web results, notes cited [1], web cited [W1].
* **approve_web** is the human-in-the-loop hook: `auto` accepts the results (or applies an `approve_fn` policy such as a domain allowlist), `interrupt` pauses the graph until the student approves (`POST /ask/resume`), `deny` never uses the web.
* **compose** picks the route (`notes`, `mixed`, `web` or `abstain`) and emits the sources event; with no usable source the answer is "I don't have enough information in your documents to answer that."

Set `RAG_PIPELINE=baseline` to get the Phase 1 behaviour back.

### Study mode: supervisor + tutor, quiz, grader and reviewer agents (`rag/study.py`)

```
                       ┌─► tutor ⇄ tutor_check ──────────────────────────────────────────┐
START ─► supervisor ───┼─► quiz_generate ─► quiz_check ─► quiz_review ─► quiz_ask ───────┼─► finish ─► END
                       ├─► grade ────────► grade_check ─► grade_review ─► grade_record ──┤
                       └─► progress / plan / skip ───────────────────────────────────────┘
          (*_check = reviewer agent; quiz_review and grade_review can pause with interrupt())
```

* **supervisor** routes each message. Rules by default (free and predictable): a button in the UI (`action`) wins; while a quiz question is open the next message is graded unless it asks for a hint, skips, or asks something new; "quiz me on ..." goes to the quiz; "how am I doing" to progress; "what should I study?" to the planner; everything else to the tutor. `SUPERVISOR=llm` lets the chat model classify instead.
* **tutor** gets passages from the corrective-RAG graph (`build_crag_graph(..., with_generation=False)` used as a subgraph) and replies in **Socratic** mode: one cited hint and one guiding question, without handing over the answer. Its level adapts to the student's mastery of the closest concept, and it is told which of that topic's prerequisites the planner thinks the student has not got yet, so it can start from them. **Explain** mode gives a direct, cited explanation. "Hint" on an open quiz question asks the tutor for a hint on that question.
* **quiz_generate** picks the next question from this session's queue; for a plain "quiz me" it follows the planner's first task (a due review from the quiz bank, else new items on the topic it picked); for "quiz me on X" it writes new items on X, with a heads-up when X builds on something the student has not got yet. Each item keeps its reference answer and source passage; items without a valid source or that repeat the bank are dropped.
* **quiz_review** (human in the loop, `QUIZ_APPROVAL=interrupt`): new items wait for a person to approve, edit or reject them before any student sees them. Approved items go into the quiz bank and come back in reviews.
* **grade** scores the answer against the reference answer and source passage (0, 0.25, 0.5, 0.75, 1) with a confidence. **grade_review** (`GRADE_REVIEW=interrupt`) sends grades with confidence below `GRADE_CONFIDENCE` (0.7), or a partial-credit score in `GRADE_REVIEW_BAND` (0.5, 0.75), to a person, who accepts, changes or discards them, so a doubtful grade never changes the learner model on its own.
* **reviewer** (`rag/reviewer.py`, the `*_check` nodes, `REVIEWER=llm` by default, `off` to skip) checks the other agents' work before it reaches the student or the learner model. It can use a different model (`REVIEWER_MODEL`) for a more independent check.
  * **tutor_check**: free rule checks first (the reply cites a passage, and only passages that exist), then an LLM check that every claim is supported by the passages and, in Socratic mode, that the reply does not hand over the whole answer. A failing reply is sent back to the tutor with the reviewer's feedback (`REVIEW_REVISIONS`, default 1); the UI drops the streamed text on a `revise` event and shows the new reply. If it still fails, the reply gets a visible caveat and is logged for a person (`GET /review/flags`).
  * **quiz_check**: each new item must be answerable from its source passage with a correct, supported key and an unambiguous question. Failing items are sent back for replacements once; replacements that still fail are flagged, and flagged items always go to a person in quiz_review, even with `QUIZ_APPROVAL=auto`.
  * **grade_check**: the reviewer grades the answer itself with the same rubric. If it is more than 0.25 away, or the feedback contradicts the score, the grade goes back to the grader with the reviewer's critique. If they still disagree, the grade goes to a person with both scores (`GRADE_REVIEW=interrupt`).
* **grade_record** updates the learner model (`rag/learner.py`): mastery per concept with Bayesian Knowledge Tracing (partial credit), and the next review date with SM-2 (1 day, 6 days, then interval x ease, at most a year; a miss restarts it; a right answer before the review is due restarts the current interval instead of lengthening it, so several questions in one sitting do not push the next review weeks out).
* **plan** is the study planner agent (`rag/planner.py`). From the learner model and the topic map it builds "what to study today", one task per topic, in this order: reviews that are due (most overdue first), prerequisites the student is missing for a topic they are stuck on or about to start (the deepest one first), weak topics (weakest first), new topics whose prerequisites are ready (ones that unlock the most first), then optional refreshes of mastered topics. Topics whose prerequisites are not ready (mastery below `PREREQ_READY`, 0.6, or a review of them is due) wait, and the plan says what they wait for. It is plain rules over the learner model: free, predictable and tested. The plan is on the side panel of `/study` (`GET /plan/{learner}`), and it steers the tutor and the quiz as above.

**Long-term memory.** Everything the app knows about a student is in `data/learner.db` (SQLite), keyed by the learner name: mastery and review schedule per topic, every graded answer, and the topic map. It survives restarts and new sessions, and the study page remembers the learner name in the browser. (The chat transcript of a session is still in memory only.) The topic map comes from topics of approved quiz items, topics a person adds (`POST /curriculum/topics`, cycles are refused), and topics the model finds in the notes with their prerequisites (`POST /curriculum/propose`, "Find topics in my notes" on the study page); proposed topics wait for a person to approve or untick them (`POST /curriculum/decide`) before the planner uses them.

Each session is a LangGraph thread with a checkpointer, so the open question, the queue and the chat history carry over between messages and paused runs can be resumed. Generating and reviewing are separate nodes because a resumed node runs again from the start: the model is not called twice when the person answers.

---

## Getting Started

### Prerequisites

- Python 3.11+
- Node.js 18+
- Docker Desktop
- OpenAI API key

### 1. Clone the repository

```bash
git clone https://github.com/msbhullar/rag-study-companion.git
cd rag-study-companion
```

### 2. Set up Python environment

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. Set up environment variables

Copy `.env.example` to `.env` and fill in your key:

```env
OPENAI_API_KEY=your_openai_api_key_here
DATABASE_URL=postgresql://postgres:password@localhost:5432/studydb
# Optional: OPENAI_MODEL, JUDGE_MODEL, LLM_TEMPERATURE, MEMORY_TURNS
# Optional web search fallback: TAVILY_API_KEY=tvly-...  (free tier at tavily.com)
# Optional: WEB_APPROVAL=interrupt to approve web sources before they are used
# See .env.example for every corrective-RAG setting
```

### 4. Start the vector database

```bash
docker run -d \
  --name pgvector-db \
  -e POSTGRES_PASSWORD=password \
  -e POSTGRES_DB=studydb \
  -p 5432:5432 \
  pgvector/pgvector:pg16
```

### 5. Ingest PDFs

```bash
python ingest.py                 # ingests sample.pdf and RAG_Study_Companion_Study_Material.pdf
python ingest.py my_notes.pdf    # or any PDFs you choose
```

Re-ingesting a file replaces its chunks instead of duplicating them.
**Upgrading from the old version?** The vector tables changed (new `langchain-postgres` schema and chunk metadata), so run `python ingest.py --reset` once.

Or use the Dagster pipeline UI for a visual run:

```bash
dagster dev -f pipeline.py
# Open http://localhost:3000 and click Materialize all
```

### 6. Start the backend API

```bash
uvicorn api:app --reload --port 8000
```

### 7. Start the frontend

```bash
cd frontend
npm install
npm run dev
# Open http://localhost:3000 (set NEXT_PUBLIC_API_URL if the API is not on localhost:8000)
```

You can also chat in the terminal with `python main.py`.

Study mode is at `http://localhost:3000/study`. Mastery, review dates and the quiz bank are stored in `data/learner.db` (SQLite, git-ignored).

---

## How to Use

1. Open `http://localhost:3000` in your browser
2. Type a question about your study materials and press Enter or click Send
3. To add new documents, click **Upload PDF** and select a file
4. Follow-up questions work naturally — the assistant remembers the last 3 exchanges
5. Each answer lists the file and page of every source it cites
6. Open **Study mode** to be tutored and quizzed: ask a question for a Socratic hint, say "quiz me on <topic>", answer, and use **Hint** / **Skip**. Approve or edit new quiz questions when asked, and check any grade the grader is unsure about. The side panel shows mastery per topic and what is due for review
7. If your notes don't cover a question, the answer is labelled **From the web, not your notes** and its web sources are clickable links (needs `TAVILY_API_KEY`; otherwise the assistant says it doesn't know)

---

## Retrieval Strategies

### Sentence-Window Retrieval
Used for factual questions and as the default. Finds the top 4 chunks, then adds the chunk before and after each one (by `chunk_index`, from the same file) so an answer that spills over a chunk boundary is not lost. Windows that overlap are merged, so no chunk is sent to the LLM twice.

### Auto-Merging Retrieval
Used for broad questions ("summarize", "list all", "overview", "what topics", "everything about"). Finds the top 6 chunks; when 2 or more come from the same page of the same file they are merged, in reading order, into one passage.

### Query Router
A keyword router picks the strategy: summary keywords → auto-merging, everything else → sentence-window.

### Hybrid search and re-ranking (`rag/hybrid.py`)
Every strategy asks the store for its top chunks, and the store answers in three steps:

1. **Vector search** (pgvector, cosine) and **BM25 keyword search** each return their top 20 chunks. BM25 catches exact terms the embedding blurs: acronyms, function names, numbers, module titles.
2. **Reciprocal rank fusion** merges the two lists: `score = Σ 1 / (60 + rank)`. It uses only ranks, so the two very different score scales never have to be compared.
3. A **cross-encoder** (`cross-encoder/ms-marco-MiniLM-L-6-v2`) reads the question and each fused candidate together and re-orders them; the top k go on to the sentence-window or auto-merging step.

The BM25 index is built in memory from the collection and rebuilt when the collection changes. Each chunk keeps its cosine `score` (the corrective-RAG heuristic grader's thresholds are calibrated on it) and gains `vector_rank`, `bm25_rank`, `rrf_score` and `rerank_score`. Both parts can be switched off with `HYBRID_SEARCH=false` and `RERANKER=none`.

### De-duplication
Search results are de-duplicated by chunk id and by normalised text before they reach the LLM.

---

## Evaluation

```bash
python -m eval.run_eval                 # retrieval + answer metrics (answer metrics need OPENAI_API_KEY)
python -m eval.run_eval --skip-answers  # retrieval metrics only: no API calls, no database
python -m eval.run_eval --store pg      # evaluate against the live pgvector database
python -m eval.run_eval --hybrid off --reranker none   # plain vector search, for before/after comparisons
```

The test set (`eval/testset.jsonl`) has 135 questions written from the two bundled PDFs: 125 answerable questions, each labelled with exact evidence quotes, the file and the pages, plus 10 questions the documents cannot answer. A retrieved passage counts as relevant when it contains an evidence quote, so the labels stay valid when chunking changes. See [eval/README.md](eval/README.md) for the metrics and how to add questions.

**Baseline** (`eval/results/baseline.md`, all-MiniLM-L6-v2, chunk size 512 characters, overlap 50):

| strategy        | hit rate | recall | MRR   | precision | passages | context chars |
|-----------------|----------|--------|-------|-----------|----------|---------------|
| basic (top 4)   | 0.880    | 0.876  | 0.687 | 0.228     | 4.0      | 1589          |
| sentence_window | 0.944    | 0.944  | 0.863 | 0.443     | 2.5      | 3560          |
| auto_merging    | 0.920    | 0.916  | 0.779 | 0.225     | 4.6      | 2330          |
| auto (router)   | 0.944    | 0.944  | 0.863 | 0.441     | 2.5      | 3555          |

**Corrective RAG vs baseline** (`eval/results/crag-heuristic.md`, free heuristic grader, keyword rewriter, no web calls):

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

**Answer quality, baseline vs corrective RAG** (`eval/results/baseline-answers.md`, all 135 questions, `gpt-5.6-terra` answering and judging, LLM grader and rewriter, no web search):

| answer metric | baseline | corrective RAG |
|---|---|---|
| faithfulness | 0.992 | 0.985 |
| answer relevance | 0.984 | 1.000 |
| correctness | 0.964 | 0.986 |
| citation rate | 1.000 | 1.000 |
| false refusals (answerable) | 0.016 | 0.008 |
| abstained when unanswerable | 1.000 | 1.000 |

With the LLM grader, corrective RAG keeps the same hit rate (0.944) while precision rises from 0.441 to 0.696 with 28% less context, it never sends an answerable question to the fallback (0 / 125), and it flags all 10 unanswerable questions as weak (8 / 10 abstain before generation). Three CRAG answers (q114, q116, q117) failed with a transient connection error and are left out of its averages. The newer model already abstains on all unanswerable questions in the baseline too, so the abstention gain from Phase 2 shows up in routing (no wasted generation, web fallback when enabled) rather than in the final answers. Web metrics need `TAVILY_API_KEY`.

**Hybrid search + re-ranking** (`eval/results/before-hybrid.md` vs `eval/results/after-hybrid-rerank.md`, all 135 questions, `gpt-5.6-terra` answering and judging, LLM grader and rewriter, no web search):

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

**Study agents** (`python -m eval.run_study_eval`, see the header of `eval/run_study_eval.py` for how each metric is built):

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

**Reviewer agent** (`python -m eval.run_study_eval --only reviewer`, same 54 questions, reviewer on the same model as the agents, `eval/results/phase3-reviewer.md`):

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

**Study planner** (`python -m eval.simulate_planner`, no API calls, about 20 seconds; the model is in the file header, results in `eval/results/planner-sim.md`). 200 simulated students with hidden memories that are learned (only once the prerequisites are remembered) and forgotten over time, a 12-topic RAG course with prerequisites, 6 questions a day for 30 days. Each policy chooses the next topic from what the app can see (the real learner model):

| policy | retained day 7 | retained day 14 | retained day 30 | learned day 30 | wasted questions |
|---|---|---|---|---|---|
| planner | 32.3% | 53.3% | **90.0%** | 99.5% | 6.0% |
| Phase 3 "quiz me", student picks new topics at random | 14.3% | 27.1% | 59.4% | 75.4% | 54.4% |
| Phase 3 "quiz me", student picks new topics in syllabus order | 33.3% | 54.7% | 87.8% | 99.4% | 4.6% |
| syllabus order, no reviews | 14.7% | 13.6% | 29.3% | 86.9% | 61.6% |
| random topic | 14.4% | 26.2% | 53.4% | 79.2% | 49.5% |

*Retained*: expected share of topics the student would answer from memory (± about 1-3 points, 95% CI). *Wasted*: questions on a topic whose prerequisites the student did not remember. The planner gets students to the same place as a careful student who already knows the right order (about 1 point behind in the first two weeks, +2.2 ± 1.1 points by day 30), and far ahead of one who does not (+30.6 ± 2.8 points, 98% of students better off), because it knows the prerequisites and keeps reviews coming. It is a simulation with assumed parameters, not a study with real students.

## Tests

```bash
pytest -q
```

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

## Run with Docker

The whole app (Postgres + pgvector, FastAPI backend, Next.js frontend) runs with Docker Compose:

```bash
cp .env.example .env               # add OPENAI_API_KEY; DATABASE_URL is set by compose
docker compose up -d --build       # db, api (http://localhost:8000/docs) and web (http://localhost:3000)
docker compose run --rm ingest     # first run only: load the bundled PDFs (or pass your own paths)
```

The API image uses CPU-only PyTorch and downloads the embedding model at build time, so containers start
without calling Hugging Face. The learner database (`/app/data`) and Postgres data live in named volumes.

---

## Deploy

The two images are built by CI on every pull request and pushed to GitHub Container Registry on every
merge to `main`: `ghcr.io/msbhullar/rag-study-companion-api` and `ghcr.io/msbhullar/rag-study-companion-web`
(tagged `latest` and `sha-<commit>`). Any host that runs containers can serve them:

1. **Database:** any Postgres 16+ with the `vector` extension (Neon, Supabase, AWS RDS, Cloud SQL, or the
   `pgvector/pgvector` image). The app creates the extension and tables on first use.
2. **API:** run the `api` image with `DATABASE_URL`, `OPENAI_API_KEY` and `CORS_ORIGINS=<frontend URL>`.
   It listens on `$PORT` (default 8000), has a `/health` check, and keeps the learner model in `/app/data`
   (attach a persistent disk there). Load documents once with
   `docker run --rm -e DATABASE_URL=... ghcr.io/msbhullar/rag-study-companion-api python ingest.py`.
3. **Frontend:** the browser calls the API directly, and Next.js bakes `NEXT_PUBLIC_API_URL` in at build time.
   Set the repository variable `PUBLIC_API_URL` (Settings > Secrets and variables > Actions > Variables)
   to the API's public URL so CI builds the `web` image for it, or deploy `frontend/` to Vercel with that
   environment variable.

On a single VM, `docker compose up -d` with `PUBLIC_API_URL` and `CORS_ORIGINS` set in the shell is enough.
Platforms such as Render, Railway, Fly.io or Google Cloud Run can run each image as its own service.
Images pushed to GHCR start private; make them public in the package settings if your host pulls without credentials.

---

## Restarting the Project

```bash
# 1. Start the database
docker start pgvector-db

# 2. Activate Python environment
source venv/bin/activate

# 3. Start the backend
uvicorn api:app --reload --port 8000

# 4. Start the frontend (new terminal)
cd frontend && npm run dev
```

---

## Future Improvements

- Add user authentication
- Support multiple document collections per user
- Persist study sessions (chat transcript, open question) across API restarts (a SQLite or Postgres LangGraph checkpointer instead of the in-memory one); the learner's memory already persists
- Log in students instead of trusting the learner name typed on the study page
- Fit the BKT parameters to real student answers once there are enough of them

---

## Author

Maninderjit Bhullar
Master of Computer Science — Arizona State University
