# DocChat — Agentic RAG over FDA Drug Labels

> **Verified document Q&A with LangGraph orchestration, hybrid retrieval, and dual safety guards against hallucination and out-of-scope answers.**

![Python](https://img.shields.io/badge/python-3.11+-blue)
![LangGraph](https://img.shields.io/badge/LangGraph-0.2+-green)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-teal)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

![DocChat demo](DocChat.gif)

---

## Overview

DocChat is a production-style **Corrective Agentic RAG** system built on [LangGraph](https://github.com/langchain-ai/langgraph). It answers clinical questions exclusively from indexed FDA drug-label documents — with safeguards that fall back to an honest "I don't know" when it cannot find or verify an answer. Every response shows a verification trail: relevance status, groundedness status, retry count and source citations.

The project was built as a portfolio piece demonstrating:
- **Agentic pipeline design** with conditional edges and self-correcting loops
- **Hybrid retrieval** (BM25 keyword + ChromaDB semantic + RRF fusion)
- **Dual LLM-as-judge safety layers** (relevance grading *per chunk* + groundedness verification)
- **FastAPI + vanilla JS frontend** served from a single process

---

## Architecture

### Agent graph (`backend/graph.py`)

```mermaid
flowchart TD
    START([User question]) --> retrieve["retrieve<br/>BM25 + ChromaDB, RRF, top 5"]
    retrieve --> grade["grade_relevance<br/>judges each chunk, temp=0"]

    grade -->|"at least 1 relevant"| generate["generate_answer<br/>relevant chunks only"]
    grade -->|"none, fewer than 2 rewrites"| rewrite["rewrite_query"]
    grade -->|"none after 2 rewrites"| fallback["fallback"]
    rewrite --> retrieve

    generate --> check["check_groundedness<br/>judge, temp=0"]
    check -->|"grounded"| DONE([Answer + sources])
    check -->|"1st failure"| generate
    check -->|"2nd failure"| fallback
    fallback --> FB([Out-of-scope or unverified message])
```

Both loops are bounded: up to **2 query rewrites** and **1 answer regeneration**. After that the user gets a clear fallback message with no sources.

### System overview

```mermaid
flowchart LR
    subgraph Ingestion["Ingestion (offline)"]
        FDA[openFDA API] --> fetch[fetch_fda_labels.py]
        fetch --> raw[(data/raw_labels)]
        raw --> docling["Docling + HybridChunker<br/>max 512 tokens"]
        docling --> embed[text-embedding-3-small]
    end

    embed --> chroma[(ChromaDB)]
    docling --> bm25[(BM25 index)]

    subgraph Serving["Serving (online)"]
        UI[Vanilla JS UI] -->|"POST /chat"| API[FastAPI]
        API --> agent[LangGraph agent]
        agent --> llm[gpt-4o-mini]
    end

    agent -->|"dense search"| chroma
    agent -->|"keyword search"| bm25
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| **Orchestration** | LangGraph `StateGraph` with conditional edges |
| **LLM** | `gpt-4o-mini` via OpenAI API |
| **Embeddings** | `text-embedding-3-small` (1536 dims) via OpenAI API |
| **Document parsing** | [Docling](https://github.com/DS4SD/docling) (PDF, DOCX, HTML, TXT) |
| **Chunking** | Docling `HybridChunker` (structure-aware, respects section headings) |
| **Vector store** | ChromaDB (persistent, local) |
| **Keyword search** | BM25Okapi (`rank-bm25`) with stopword filtering |
| **Retrieval fusion** | Reciprocal Rank Fusion (RRF) |
| **Backend** | FastAPI + Uvicorn (also serves the frontend as static files) |
| **Frontend** | Vanilla HTML / CSS / JavaScript |
| **Data source** | [openFDA Drug Label API](https://open.fda.gov/apis/drug/label/) |

---

## Project Structure

```
DocChat-agentic/
│
├── backend/                   # FastAPI app + LangGraph pipeline
│   ├── main.py                # FastAPI entry point; serves frontend at /
│   ├── graph.py               # LangGraph StateGraph (all nodes + edges)
│   ├── retrieval.py           # HybridRetriever: BM25 + ChromaDB + RRF
│   └── llm.py                 # OpenAI API calls (embeddings + chat)
│
├── frontend/                  # Single-page chat UI (no build step needed)
│   ├── index.html
│   ├── style.css
│   └── script.js
│
├── scripts/
│   ├── fetch_fda_labels.py    # Download drug labels from openFDA API → data/raw_labels/
│   ├── ingest_pipeline.py     # Docling → chunk → embed → ChromaDB + BM25
│   └── diagnostics/           # Standalone debug scripts (not part of app)
│       ├── diagnose_retrieval.py
│       ├── diagnose_relevance_judge.py
│       └── diagnose_groundedness.py
│
├── tests/                     # Unit, pipeline (mocked) and end-to-end tests
├── Dockerfile                 # Multi-stage build, non-root user
├── docker-compose.yml         # `app` and one-shot `ingest` services
├── env.example                # Environment variables template
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Clone & install

```bash
git clone https://github.com/ehabelshridy/DocChat-agentic.git
cd DocChat-agentic

python -m venv venv
# Windows:  venv\Scripts\activate
# macOS/Linux: source venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp env.example .env
# Open .env and set OPENAI_API_KEY=sk-xxxxxxxxxxxxxxxxxx
```

Get a key at [platform.openai.com/api-keys](https://platform.openai.com/api-keys).

### 3. Fetch FDA drug labels

```bash
# Download 100 drug labels from the openFDA API
python scripts/fetch_fda_labels.py --limit 100 --out data/raw_labels

# Or search for specific drugs by name
python scripts/fetch_fda_labels.py --search "betadine" --limit 10 --out data/raw_labels
python scripts/fetch_fda_labels.py --search "metformin" --limit 20 --out data/raw_labels
```

> This creates one `.txt` file per drug in `data/raw_labels/`, formatted with Markdown-style section headers (e.g. `## Dosage and Administration`) so Docling can parse them section-by-section.

### 4. Index the documents

```bash
# Parse, chunk, embed, and index into ChromaDB + BM25
python scripts/ingest_pipeline.py --input-dir data/raw_labels --chroma-dir chroma_db
```

> ⚠️ Re-run this command whenever you add new documents or change the chunking/tokenizer logic.

### 5. Run the app

```bash
cd backend
uvicorn main:app --reload --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) — the backend serves the frontend directly. One process, one port, no separate static file server.

---

## Running with Docker

A simpler alternative to the manual setup above — no Python environment needed on the host machine.

### Prerequisites
- [Docker Desktop](https://www.docker.com/products/docker-desktop/) installed and running
- A `.env` file with your `OPENAI_API_KEY` (see step 2 above)

### 1. Build the image

```bash
docker compose build
```

### 2. Fetch data and build indexes (run once)

```bash
docker compose run --rm ingest
```

This fetches 100 FDA drug labels from openFDA and builds the ChromaDB + BM25 indexes inside a Docker volume. Only needs to run once — data persists between container restarts.

### 3. Start the app

```bash
docker compose up app
```

Open [http://localhost:8000](http://localhost:8000).

### Useful Docker commands

```bash
# Run in background
docker compose up app -d

# View logs
docker compose logs -f app

# Stop the app
docker compose down

# Rebuild after code changes
docker compose build --no-cache
docker compose up app
```

---

## Testing

The test suite has three layers — run whichever fits your context.

### Test structure

| File | What it tests | Needs API? | Needs index? | Speed |
|---|---|---|---|---|
| `tests/test_unit.py` | Tokenizer, RRF, JSON parsing | No | No | < 1s |
| `tests/test_pipeline.py` | Graph routing (LLM mocked) | No | No | < 5s |
| `tests/test_e2e.py` | Full pipeline on real data | Yes | Yes | ~30s |

### Run the offline tests (no API key or index required)

```bash
pytest tests/test_unit.py tests/test_pipeline.py -v
```

### Run all tests (requires `OPENAI_API_KEY` in `.env` and an indexed `chroma_db/`)

```bash
pytest tests/ -v
```

---

## Key Design Decisions

### Why per-chunk relevance grading?

The naive approach (grade all retrieved chunks together as one blob) fails when hybrid retrieval returns one relevant chunk mixed with several irrelevant ones — the LLM judge sees more noise than signal and rejects everything. Grading each chunk independently keeps the relevant chunk regardless of how much noise surrounds it.

### Why temperature=0 on the judge nodes?

`grade_relevance_node` and `check_groundedness_node` make binary `true`/`false` decisions. A temperature above 0 lets a judge model flip its verdict on *identical input* across calls. Setting `temperature=0.0` makes these classification decisions as deterministic as the underlying model allows. `generate_answer_node` and `rewrite_query_node` use `temperature=0.2`/`0.3` since those are genuinely creative text-generation tasks.

### Why hybrid retrieval (BM25 + dense)?

Dense (semantic) search is excellent at matching *meaning* but weak on exact terms: drug names, dosage codes (`500mg`), NDC codes. BM25 is excellent on exact terms but blind to paraphrase. Combining both via Reciprocal Rank Fusion (RRF) captures the strengths of each — validated empirically: "renal impairment dosage 500mg" retrieving the correct chunk via BM25 even when the semantic query returned unrelated drugs.

### Why Docling?

Docling parses document *structure* (section headings, tables, lists) rather than treating a file as a flat string. The `HybridChunker` respects section boundaries, so every chunk carries a `headings` metadata field (e.g. `Dosage and Administration`). This lets the retriever and the judge reason about *which section* an answer comes from, not just keyword overlap.

---

## Diagnostics

Three standalone scripts help isolate pipeline problems without running the full app:

```bash
# Check what the retriever actually returns for a query
python scripts/diagnostics/diagnose_retrieval.py "Betadine"

# Check what the relevance judge sees and how it decides
python scripts/diagnostics/diagnose_relevance_judge.py "what is the use of betadine"

# Check the generated answer and the groundedness verdict
python scripts/diagnostics/diagnose_groundedness.py "what is the use of betadine"
```

---

## API Reference

### `POST /chat`

Request:

```json
{ "question": "What is the maximum dose of Metformin for renal impairment?" }
```

Response (illustrative values):

```json
{
  "answer": "...",
  "sources": [
    { "source_file": "Metformin_a1b2c3d4.txt", "section": "Dosage and Administration" }
  ],
  "relevance_retries": 0,
  "generation_retries": 0
}
```

`sources` is empty when the answer is a fallback message.

### `GET /health`

```json
{ "status": "ok" }
```

---

## Known Issues

- The query tokenizer in `retrieval.py` drops `use`/`uses`, while the index keeps them. `test_keeps_use_and_uses` fails until this is fixed.
- In `docker-compose.yml`, line breaks split the `ingest_pipeline.py` command. Indexing runs with default paths, then the service exits with an error.

---

## Disclaimer

A portfolio project, not a medical device. Do not use it for clinical decisions.

---

## License

MIT

---

## Author

**Ehab El-Shridy** — AI Developer specializing in Agentic AI and RAG systems.

[![GitHub](https://img.shields.io/badge/GitHub-ehabelshridy-black?logo=github)](https://github.com/ehabelshridy)
