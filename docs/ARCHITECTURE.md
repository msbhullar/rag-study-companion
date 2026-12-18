# Architecture

How each part of the RAG Study Companion works. For a summary and quickstart see the [README](../README.md); for the numbers see [EVALUATION.md](EVALUATION.md).

## Q&A pipeline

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

## Corrective RAG graph (`rag/crag.py`)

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

## Study mode: supervisor + tutor, quiz, grader and reviewer agents (`rag/study.py`)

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

## MCP integrations (`rag/mcp_hub.py`)

Outside services (web search, Google Drive, Google Calendar, Canvas, Notion) are reached through MCP servers listed in `mcp_servers.json`, via one client that keeps a session per server. Corrective RAG calls the search tool, the importer calls Drive / Canvas / Notion tools, the planner writes approved sessions to the calendar and reads old ones back, and the course assistant is a tool-calling agent over every read-only tool. Details, endpoints and setup: [MCP.md](MCP.md).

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
│   ├── web_search.py          # Optional web search providers (Tavily SDK, or any MCP search tool) behind one interface
│   ├── mcp_hub.py             # MCP client: one session per server in mcp_servers.json, sync API, allow lists
│   ├── course_sources.py      # Import slides and notes from Google Drive, Canvas and Notion over MCP
│   ├── calendar_plans.py      # Study plan -> Google Calendar sessions (preview, save) and session history
│   ├── mcp_agent.py           # Course assistant: tool-calling agent over the read-only MCP tools
│   └── google_auth.py         # Google OAuth refresh-token flow for the Drive and Calendar MCP servers
├── ingest.py                  # Ingest PDFs into pgvector (re-ingesting a file replaces it)
├── retriever.py               # Basic retrieval demo
├── advanced_retriever.py      # Sentence-window / auto-merging demo
├── chain.py                   # Minimal LCEL chain (basic retrieval -> prompt -> LLM)
├── memory_chain.py            # CLI chat with memory and citations
├── main.py                    # CLI entry point (runs memory_chain)
├── api.py                     # FastAPI backend: /ask, /ask/resume, /ask/sync, /study, /study/resume, /learner, /plan, /curriculum, /quiz/items, /upload, /mcp/status, /sources, /plan/{id}/calendar, /assistant
├── mcp_servers.json           # MCP servers the app uses and the tools it may call on each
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

