import os
from pathlib import Path
from dotenv import load_dotenv

# Suppress HuggingFace symlink warning on Windows (safe to ignore)
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# Load environment variables
load_dotenv()

# Base directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
INDEX_DIR = DATA_DIR / "index"
DOCUMENTS_DIR = DATA_DIR / "documents"
BENCHMARK_DIR = DATA_DIR / "benchmark"
REPORTS_DIR = DATA_DIR / "reports"

# Ensure all directories exist
for directory in [DATA_DIR, INDEX_DIR, DOCUMENTS_DIR, BENCHMARK_DIR, REPORTS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Credentials - xAI Grok API
XAI_API_KEY = os.getenv("XAI_API_KEY") or os.getenv("GROK_API_KEY", "")
XAI_BASE_URL = os.getenv("XAI_BASE_URL", "https://api.x.ai/v1")
IS_OFFLINE = not bool(XAI_API_KEY)

# Grok Model config
# Use GROK_MODEL or XAI_MODEL env var to override.
GROK_MODEL = os.getenv("GROK_MODEL") or os.getenv("XAI_MODEL", "llama-3.3-70b-versatile")
XAI_TIMEOUT_SECONDS = float(os.getenv("XAI_TIMEOUT_SECONDS", "60"))
# Fast timeout for security/query classification calls (should be near-instant)
LLM_FAST_TIMEOUT_SECONDS = float(os.getenv("LLM_FAST_TIMEOUT_SECONDS", "10"))

# Embeddings: Always local (xAI does not have a public embeddings endpoint)
LOCAL_EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# RAG Settings
RRF_K = 60
RETRIEVAL_TOP_K = 20  # Candidates to fetch from FAISS and BM25 before RRF
RERANK_TOP_K = 5      # Chunks to feed into LLM after CrossEncoder re-ranking
CHUNK_SIZE = 600      # Target character length per chunk
CHUNK_OVERLAP = 100   # Overlap between consecutive chunks

# Cross-Encoder re-ranking model (local, no API cost)
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
