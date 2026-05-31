import os
import json
import pickle
import shutil
import threading
from pathlib import Path
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, UploadFile, File, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from backend import config
from backend.ingestion import run_ingestion_pipeline
from backend.retrieval import clear_index_cache
from backend.evaluation import run_rag_pipeline, run_evaluation_benchmark, BENCHMARK_PATH
from backend.llm_client import get_grok_client, get_fast_client

app = FastAPI(
    title="TEYZIX CORE RAG Engine",
    description="Production-grade Retrieval-Augmented Generation for Enterprise Knowledge Querying",
    version="1.0"
)

# CORS middleware for open accessibility
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Active evaluation task state
eval_state = {
    "status": "idle",
    "last_run": None,
    "last_results": None,
    "error": None
}

class QueryRequest(BaseModel):
    query: str

class QueryResponse(BaseModel):
    query: str
    answer: str
    citations: List[Dict[str, Any]]
    latency_ms: Dict[str, float]
    security_flagged: bool
    fallback_used: bool

# Ensure documents folder has TEYZIX_CORE_RAG_PRD.docx copied by default so there is context to index
def copy_initial_documents():
    src_prd = Path("d:/TEYZIX/RAG intelligence/TEYZIX_CORE_RAG_PRD.docx")
    dest_prd = config.DOCUMENTS_DIR / "TEYZIX_CORE_RAG_PRD.docx"
    if src_prd.exists() and not dest_prd.exists():
        try:
            shutil.copy2(src_prd, dest_prd)
            print("Copied TEYZIX_CORE_RAG_PRD.docx to active documents folder.")
        except Exception as e:
            print(f"Failed to copy initial PRD: {e}")

copy_initial_documents()

@app.post("/ingest", summary="Ingest corporate files")
async def ingest_documents(files: List[UploadFile] = File(...)):
    """
    Ingest one or more files (PDF, TXT, MD, JSON) into the corporate knowledge base.
    """
    saved_files = []
    for file in files:
        if not file.filename:
            continue
        dest_path = config.DOCUMENTS_DIR / file.filename
        try:
            with open(dest_path, "wb") as f:
                shutil.copyfileobj(file.file, f)
            saved_files.append(file.filename)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to save {file.filename}: {str(e)}")
            
    # Trigger reindexing of documents
    try:
        clear_index_cache()
        num_chunks = run_ingestion_pipeline()
        return {
            "status": "success",
            "message": f"Successfully ingested {len(saved_files)} files.",
            "files": saved_files,
            "total_chunks_indexed": num_chunks
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion compilation failed: {str(e)}")

@app.post("/reindex", summary="Force full reindexing")
async def reindex_corpus():
    """
    Clear index memory, scan documents folder and rebuild FAISS + BM25 indices.
    """
    try:
        clear_index_cache()
        num_chunks = run_ingestion_pipeline()
        return {
            "status": "success",
            "message": "Full system re-indexing completed.",
            "total_chunks_indexed": num_chunks
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Reindexing failed: {str(e)}")


@app.post("/reload-config", summary="Reload .env and reset LLM client cache")
async def reload_config():
    """
    Reload the .env file and clear the LLM client lru_cache so new API keys
    or base URLs take effect without a full server restart.
    """
    from dotenv import load_dotenv
    load_dotenv(override=True)

    # Reload config module values
    import importlib
    import backend.config as cfg_module
    importlib.reload(cfg_module)

    # Clear cached LLM clients so they are rebuilt with new config
    get_grok_client.cache_clear()
    get_fast_client.cache_clear()

    return {
        "status": "reloaded",
        "message": "Environment reloaded. LLM clients reset.",
        "is_offline": cfg_module.IS_OFFLINE,
        "base_url": cfg_module.XAI_BASE_URL,
        "model": cfg_module.GROK_MODEL,
    }

@app.post("/query", response_model=QueryResponse, summary="Perform citation-grounded Q&A query")
async def execute_query(request: QueryRequest):
    """
    Submit a query. Undergoes Guardrails -> Rewrite -> Hybrid Retrieval -> RRF -> CrossEncoder Rerank -> LLM Grounded generation.
    Returns structured answer, inline citations, and per-stage latency breakdown.
    """
    try:
        payload, latencies = run_rag_pipeline(request.query)
        return QueryResponse(
            query=request.query,
            answer=payload["answer"],
            citations=payload["citations"],
            latency_ms=latencies,
            security_flagged=payload["security_flagged"],
            fallback_used=payload.get("fallback_used", False)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query pipeline crashed: {str(e)}")

def run_eval_thread():
    global eval_state
    eval_state["status"] = "running"
    eval_state["error"] = None
    try:
        report = run_evaluation_benchmark()
        eval_state["status"] = "success"
        eval_state["last_run"] = report["timestamp"]
        eval_state["last_results"] = report["metrics_summary"]
    except Exception as e:
        eval_state["status"] = "failed"
        eval_state["error"] = str(e)
        print(f"Evaluation benchmark thread failed: {e}")

@app.post("/evaluate", summary="Trigger 100-question RAGAS benchmarking")
async def trigger_evaluation(background_tasks: BackgroundTasks):
    """
    Trigger the 100-question quality and latency benchmark in the background.
    """
    global eval_state
    if eval_state["status"] == "running":
        return {"status": "busy", "message": "Evaluation pipeline is already running."}
        
    background_tasks.add_task(run_eval_thread)
    return {"status": "started", "message": "100-question quality evaluation benchmark started in the background."}

@app.get("/report", summary="Retrieve evaluation reports")
async def get_evaluation_report(format: str = "json"):
    """
    Retrieve the latest benchmarking report (JSON or Markdown format).
    """
    report_json_path = config.REPORTS_DIR / "evaluation_report.json"
    report_md_path = config.REPORTS_DIR / "evaluation_report.md"
    
    if format == "markdown":
        if not report_md_path.exists():
            raise HTTPException(status_code=404, detail="Markdown report not generated. Run /evaluate first.")
        return FileResponse(report_md_path, media_type="text/markdown", filename="evaluation_report.md")
        
    # Default JSON
    if not report_json_path.exists():
        return {
            "status": "not_found",
            "message": "No evaluation runs recorded. Call /evaluate to run benchmark."
        }
        
    try:
        with open(report_json_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error reading JSON report: {str(e)}")

@app.get("/health", summary="RAG system health diagnostics")
async def check_health():
    """
    Returns indexing stats, document corpus counts, loaded variables, and hardware diagnostics.
    """
    doc_count = 0
    if config.DOCUMENTS_DIR.exists():
        doc_count = len([p for p in config.DOCUMENTS_DIR.glob("*") if p.is_file()])
        
    chunks_path = config.INDEX_DIR / "chunks.pkl"
    chunks_count = 0
    index_active = False
    
    if chunks_path.exists():
        try:
            with open(chunks_path, "rb") as f:
                chunks = pickle.load(f)
                chunks_count = len(chunks)
                index_active = True
        except:
            # If loaded cache is active
            from backend.retrieval import _chunks
            if _chunks is not None:
                chunks_count = len(_chunks)
                index_active = True
                
    # Basic system memory estimation
    import sys
    import platform
    grok_client = get_grok_client()
    llm_online = grok_client is not None
    
    return {
        "status": "healthy",
        "env": "online" if llm_online else "offline",
        "hardware": {
            "os": platform.system(),
            "python_version": sys.version.split()[0],
        },
        "llm": {
            "provider": "xAI Grok" if llm_online else "Local",
            "model": config.GROK_MODEL if llm_online else "Smart Synthesis",
            "base_url": config.XAI_BASE_URL if llm_online else None,
        },
        "corpus": {
            "total_documents": doc_count,
            "total_chunks_indexed": chunks_count,
            "index_active": index_active
        },
        "evaluator": eval_state
    }

# Serving the static UI files
frontend_dir = Path(__file__).resolve().parent.parent / "frontend"
if frontend_dir.exists():
    app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")

    # Serves the index.html at root
    @app.get("/")
    async def serve_index():
        index_file = frontend_dir / "index.html"
        if index_file.exists():
            return FileResponse(index_file)
        return {"message": "TEYZIX CORE API is running. Admin HTML not found in frontend directory."}
