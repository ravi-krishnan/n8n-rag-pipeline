# rag-n8n

A fully local, document-independent RAG (Retrieval-Augmented Generation) assistant.
Drop any set of PDFs in, ask questions, get answers grounded in those documents —
no cloud APIs, no API keys. Built and tested on an 8GB RAM / no-GPU machine using
Docker, n8n, Qdrant, and Ollama.

Currently indexed against the 7-book Harry Potter series as a test corpus.

## What's actually built so far

- **Ingestion pipeline (n8n + Docker)** — reads any PDFs dropped into `data/docs`,
  auto-splits oversized documents to avoid out-of-memory failures, chunks, embeds,
  and stores them in Qdrant. Document-independent: no filenames or content are
  hardcoded anywhere in the pipeline.
- **Answering API + chat UI (FastAPI + Streamlit)** — a plain, sequential
  pipeline (no agent framework yet): embed the question → search Qdrant for the
  top-k chunks → assemble a grounded prompt → generate an answer with a local
  Ollama model.
- **Evaluation / scoring harness** — a hand-labeled test set of questions, scored
  automatically on both retrieval quality (Precision@k, Recall@k, MRR, NDCG) and
  generation quality (Faithfulness, Answer Relevance, Answer Correctness via a
  local LLM judge), logged per run so changes can be compared over time.

## Architecture

```
Ingestion (n8n, Docker)
  data/docs/*.pdf
    -> docs_process.py (pre-split any file over N pages, flag already-processed files)
    -> Read/Write Files from Disk
    -> Extract From File (PDF -> text)
    -> Loop Over Items (batch size 1 — keeps memory bounded on large documents)
    -> Qdrant Vector Store (Insert Documents)
         |- Embeddings Ollama (nomic-embed-text)
         `- Default Data Loader -> Recursive Character Text Splitter

Answering (plain Python, outside Docker)
  Streamlit chat UI (scripts/app_streamlit.py)
    -> FastAPI backend (scripts/main.py)
         -> embed question (same Ollama embedding model as ingestion)
         -> search Qdrant (top-k, cosine similarity)
         -> assemble prompt (retrieved chunks + question)
         -> generate answer (local Ollama LLM)
    <- answer + sources + retrieved chunks

Evaluation (scorer/)
  test case/test_questions.json  (hand-written questions + gold answers +
                                   golden_passages copied directly from the
                                   source books — not derived from the index
                                   itself, to avoid circular ground truth)
    -> eval.py
         -> calls the FastAPI backend for each question
         -> passage_matching.py   : text-overlap matching (chunk IDs are NOT
                                    used as ground truth — they'd break on any
                                    re-chunking/re-embedding)
         -> retrieval_metrics.py  : Precision@k, Recall@k, MRR, NDCG
         -> generation_metrics.py : Faithfulness, Answer Relevance,
                                    Answer Correctness (local LLM as judge)
    -> eval_log_full.csv (appended per run, for tracking over time)

  fetch_test_cases.py / fetch_pdf.py — helper tools to speed up finding
  candidate passages for labeling golden_passages (via Qdrant payload filters,
  or by scanning the original PDF directly for a keyword and reporting the
  real page number for manual verification).
```

## Why these choices

- **n8n** handles ingestion because of its visual, inspectable execution log and
  built-in LangChain-based AI nodes (Vector Store, Embeddings, Text Splitter).
- **Qdrant** runs locally in Docker, has a free dashboard for inspecting
  collections, and has clients for both n8n and Python.
- **Ollama** runs natively on the host (not in Docker) so both ingestion and
  answering share the exact same local embedding model — required, since the
  question's vector and the stored chunk vectors must share the same space.
- **No LangChain/LangGraph yet** — the answering side is deliberately plain,
  sequential Python. There's no branching or retry logic yet, so adding a graph
  framework now would add complexity with no current benefit.
- **Ground truth for evaluation is raw text copied from the source books**, not
  chunk IDs and not anything derived from a vector/keyword search inside the
  system under test — both would be circular and would break the moment
  chunking or embeddings change.

## Project structure

```
rag-n8n/
├── data/
│   └── docs/                     # drop PDFs here; __small / __processed / __error
│       │                         # suffixes are added automatically by docs_process.py
│       └── harrypotter.pdf
├── scorer/
│   ├── test case/
│   │   ├── test_questions.json       # the active test set
│   │   └── test_questions_full.json
│   ├── test candidates/
│   │   └── scroll_results.json       # output of fetch_test_cases.py, for review
│   ├── eval.py                       # runs the full scoring harness
│   ├── fetch_pdf.py                  # scans the ORIGINAL pdf for keyword matches + page numbers
│   ├── fetch_test_cases.py           # pulls candidate chunks from Qdrant for review
│   ├── generation_metrics.py         # LLM-as-judge: faithfulness, relevance, correctness
│   ├── passage_matching.py           # text-overlap ground-truth matching
│   ├── retrieval_metrics.py          # Precision@k, Recall@k, MRR, NDCG
│   └── eval_log_full.csv             # log of every scored run
├── scripts/
│   ├── utils/
│   │   ├── config.py                 # all tunables (models, collection name, top_k) — no hardcoding
│   │   └── docs_process.py           # pre-split/flag large PDFs before ingestion
│   ├── app_streamlit.py              # chat UI
│   └── main.py                       # FastAPI answering backend
├── docker-compose.yml                # n8n (custom build) + Qdrant
├── dockerfile.n8n                    # n8n image w/ Python + pypdf added (for docs_process.py)
└── requirements.txt
```

## Running it

```bash
# 1. Start n8n + Qdrant
docker compose up -d --build

# 2. Pull the local models (one-time)
ollama pull nomic-embed-text
ollama pull llama3.2:3b     
ollama pull qwen3:4b     

# 3. Run the ingestion workflow in n8n (manual trigger, via the n8n UI at localhost:5678)

# 4. Start the answering API
cd scripts && uvicorn main:app --reload --port 8000

# 5. Start the chat UI (separate terminal)
streamlit run scripts/app_streamlit.py

# 6. Score the pipeline against the test set. The overlap threshold is used to check which percentage of a golden passage, should a chunk contain to be considered a golden chunk (perfect match).
cd scorer && python eval.py --overlap-threshold 0.3 --run-label "my test run 1"
```

## Current limitations (known, not yet addressed)

- No retry/self-correction loop — a poor retrieval still produces a best-effort and quickly returns 'I don't know'.
- No reranking or hybrid (keyword + vector) search.
- No automated cleanup of old vectors in Qdrant when a source document changes.
- Single-user, local only — no auth, no multi-tenancy, no deployment story yet.
- Retrieval metrics need revamping.
- Need to create a stronger test set. Only 5 questions now.
