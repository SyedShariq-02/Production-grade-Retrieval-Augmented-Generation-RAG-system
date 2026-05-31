# TEYZIX CORE - RAG Intelligence Hub

TEYZIX CORE is a production-grade, containerized Retrieval-Augmented Generation (RAG) system built with FastAPI, FAISS, BM25, and SentenceTransformers. It features a stunning glassmorphism admin dashboard, multi-stage query understanding, Reciprocal Rank Fusion, CrossEncoder re-ranking, citation grounding, injection guardrails, and RAGAS evaluations.

---

## Quick Start Manual

### 1. Requirements Setup
Ensure you have Python 3.10+ installed. Install the backend package dependencies:
```bash
pip install -r requirements.txt
```

### 2. Configuration (`.env`)
Configure your credentials in a `.env` file in the root directory:
```env
XAI_API_KEY=your_xai_api_key_here
GROK_MODEL=grok-4.3
XAI_BASE_URL=https://api.x.ai/v1
```
`GROK_API_KEY` is also accepted as an alias for `XAI_API_KEY`. If no API key is specified, the engine engages deterministic local synthesizers for offline demonstration.

### 3. Launching Server
Start the Uvicorn application server:
```bash
python -m uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```
Open **`http://localhost:8000`** in your browser to access the premium administrative console.

---

## Run with Docker (Recommended)
Install Docker Desktop first, then build and deploy the service instantly with persistent volumes using Docker Compose:
```bash
docker compose up --build -d
```
Access the dashboard at `http://localhost:8000`. Stop the cluster by running `docker compose down`.

If `docker` is not recognized on Windows, Docker Desktop is not installed or not available on PATH. You can still run the app locally:
```bash
python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

---

## 9-Stage Architecture Highlights
1. **Sanitization & Guardrails**: Prevents prompt injection attacks, Jailbreaks, and filters off-topic prompts.
2. **Query Expansion & Rewriting**: Uses LLM semantics to rewriting poorly structured prompts and generates synonyms.
3. **Ingestion & Dynamic Chunking**: Generates semantic sliding window text chunks.
4. **Hybrid Retrieval**: Queries both dense vector spaces (FAISS/Pickle) and sparse keyword tables (BM25).
5. **Reciprocal Rank Fusion**: Merges search ranks using RRF ($k=60$).
6. **CrossEncoder Re-ranking**: Pairwise similarity scoring using SentenceTransformers.
7. **Grounded Generation**: Produces context-derived answers with inline clickable document source citations.
8. **Performance Profiling**: Per-stage logging ensuring < 3.0s SLA targets.
9. **RAGAS Evaluations**: Automated benchmarking against a pre-packaged 100-question golden dataset.
