# RAG Study Companion

An AI-powered study assistant that lets you upload PDF study materials and ask natural language questions about them. Built with a production-grade RAG (Retrieval-Augmented Generation) pipeline featuring advanced retrieval strategies, conversational memory, pipeline orchestration, and a real-time chat interface.

---

## Features

- **PDF ingestion** — Upload any PDF and have it chunked, embedded, and stored automatically
- **Semantic search** — Questions are matched against your documents using vector similarity
- **Advanced retrieval** — Sentence-window and auto-merging retrieval strategies with a query router that picks the right one per question
- **Conversational memory** — The web app and CLI remember the last 3 exchanges; follow-up questions ("what are examples of it?") are rewritten into standalone questions before retrieval
- **Citations** — Answers cite their sources as [1], [2] and the UI lists the file and page for each citation
- **Corrective RAG** — A LangGraph graph grades every retrieved passage, drops weak ones, rewrites the query and retries when the notes don't cover the question, then falls back to web search or says it doesn't know instead of guessing
- **Optional web search** — Swappable provider (Tavily by default, set with `.env`). Web answers cite clickable links as [W1], [W2] and are labelled as not coming from your notes. Without a key the app simply abstains
- **Human approval hook** — With `WEB_APPROVAL=interrupt` the graph pauses (LangGraph `interrupt()`) and the student chooses whether to trust the web sources before they are used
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
| Database container | Docker (`pgvector/pgvector` image) |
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
│   ├── generation.py          # Question condensing, cited prompts, answer + streaming (baseline or crag)
│   ├── crag.py                # Corrective RAG LangGraph graph + runner (stream, interrupt, resume)
│   ├── grader.py              # Retrieval grader: LLM or heuristic, correct / ambiguous / incorrect
│   ├── rewrite.py             # Query rewriting for the retry and the web search
│   └── web_search.py          # Optional web search providers (Tavily) behind one interface
├── ingest.py                  # Ingest PDFs into pgvector (re-ingesting a file replaces it)
├── retriever.py               # Basic retrieval demo
├── advanced_retriever.py      # Sentence-window / auto-merging demo
├── chain.py                   # Minimal LCEL chain (basic retrieval -> prompt -> LLM)
├── memory_chain.py            # CLI chat with memory and citations
├── main.py                    # CLI entry point (runs memory_chain)
├── api.py                     # FastAPI backend: streaming /ask, /ask/resume, /ask/sync, /upload, /health
├── pipeline.py                # Dagster pipeline with 3 assets
├── evaluate.py                # Shortcut for `python -m eval.run_eval`
├── eval/
│   ├── testset.jsonl          # 135 labelled questions (human-reviewable)
│   ├── run_eval.py            # Runs all metrics and prints tables
│   ├── metrics.py             # Retrieval metrics
│   ├── judge.py               # LLM-as-judge answer metrics
│   ├── validate_testset.py    # Checks every evidence quote against the PDFs
│   ├── generate_testset.py    # Drafts new questions from your own PDFs for review
│   └── results/               # Saved runs (baseline.md = Phase 1, crag-heuristic.md = corrective RAG)
├── tests/                     # pytest unit tests (no database or API key needed)
├── frontend/                  # Next.js chat UI (app/page.tsx)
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

Set `RAG_PIPELINE=baseline` to get the Phase 1 behaviour back. Tutor, quiz and grading agents planned for later phases can reuse `build_crag_graph()` as a subgraph.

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

---

## How to Use

1. Open `http://localhost:3000` in your browser
2. Type a question about your study materials and press Enter or click Send
3. To add new documents, click **Upload PDF** and select a file
4. Follow-up questions work naturally — the assistant remembers the last 3 exchanges
5. Each answer lists the file and page of every source it cites
6. If your notes don't cover a question, the answer is labelled **From the web, not your notes** and its web sources are clickable links (needs `TAVILY_API_KEY`; otherwise the assistant says it doesn't know)

---

## Retrieval Strategies

### Sentence-Window Retrieval
Used for factual questions and as the default. Finds the top 4 chunks, then adds the chunk before and after each one (by `chunk_index`, from the same file) so an answer that spills over a chunk boundary is not lost. Windows that overlap are merged, so no chunk is sent to the LLM twice.

### Auto-Merging Retrieval
Used for broad questions ("summarize", "list all", "overview", "what topics", "everything about"). Finds the top 6 chunks; when 2 or more come from the same page of the same file they are merged, in reading order, into one passage.

### Query Router
A keyword router picks the strategy: summary keywords → auto-merging, everything else → sentence-window.

### De-duplication
Search results are de-duplicated by chunk id and by normalised text before they reach the LLM.

---

## Evaluation

```bash
python -m eval.run_eval                 # retrieval + answer metrics (answer metrics need OPENAI_API_KEY)
python -m eval.run_eval --skip-answers  # retrieval metrics only: no API calls, no database
python -m eval.run_eval --store pg      # evaluate against the live pgvector database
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

Answer metrics (faithfulness, relevance, correctness, citation rate, abstention, web-citation rate) are computed by an LLM judge for both pipelines side by side and need an OpenAI key (plus `TAVILY_API_KEY` to include web answers); they have not been recorded yet.

## Tests

```bash
pytest -q
```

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
- Hybrid retrieval (BM25 + vectors) and re-ranking with a cross-encoder model
- Tutor mode, quiz generator and grader
- Deploy to AWS/GCP with persistent volumes

---

## Author

Maninderjit Bhullar
Master of Computer Science — Arizona State University
