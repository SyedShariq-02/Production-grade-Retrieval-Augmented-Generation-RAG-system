import os
import json
import pickle
import math
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Tuple

# Robust import fallbacks for a zero-crash experience
try:
    import pypdf
except ImportError:
    pypdf = None

try:
    import faiss
except ImportError:
    faiss = None

try:
    import docx  # python-docx
except ImportError:
    docx = None

try:
    from rank_bm25 import BM25Okapi
except ImportError:
    # Pure-Python high-fidelity BM25Okapi fallback
    class BM25Okapi:
        def __init__(self, corpus: List[List[str]], k1: float = 1.5, b: float = 0.75):
            self.corpus_size = len(corpus)
            self.avgdl = sum(len(x) for x in corpus) / self.corpus_size if self.corpus_size > 0 else 1
            self.doc_freqs = []
            self.idf = {}
            self.doc_len = []
            
            nd = {}
            for doc in corpus:
                self.doc_len.append(len(doc))
                frequencies = {}
                for word in doc:
                    frequencies[word] = frequencies.get(word, 0) + 1
                self.doc_freqs.append(frequencies)
                for word in frequencies:
                    nd[word] = nd.get(word, 0) + 1
            for word, freq in nd.items():
                # BM25 standard IDF calculation with floor correction
                self.idf[word] = math.log((self.corpus_size - freq + 0.5) / (freq + 0.5) + 1)
                if self.idf[word] < 0:
                    self.idf[word] = 0.0001
            self.k1 = k1
            self.b = b

        def get_scores(self, query: List[str]) -> List[float]:
            scores = [0.0] * self.corpus_size
            for i in range(self.corpus_size):
                doc_len = self.doc_len[i]
                frequencies = self.doc_freqs[i]
                for word in query:
                    if word in frequencies:
                        freq = frequencies[word]
                        numerator = self.idf.get(word, 0.0) * freq * (self.k1 + 1)
                        denominator = freq + self.k1 * (1 - self.b + self.b * doc_len / self.avgdl)
                        scores[i] += numerator / denominator
            return scores

from backend import config

# NOTE: Embeddings are always generated locally via SentenceTransformers.
# xAI does not expose a public embeddings endpoint.


# Local embedding model cache — stored in <project>/data/model_cache to persist across restarts
_local_embedding_model = None
_MODEL_CACHE_DIR = str(Path(__file__).resolve().parent.parent / "data" / "model_cache")

def get_local_embedding_model():
    global _local_embedding_model
    if _local_embedding_model is None:
        try:
            from sentence_transformers import SentenceTransformer
            # Check if model already cached locally to skip slow HF download
            cache_path = Path(_MODEL_CACHE_DIR) / "all-MiniLM-L6-v2"
            if cache_path.exists():
                print(f"Loading SentenceTransformer from local cache: {cache_path}")
                _local_embedding_model = SentenceTransformer(str(cache_path))
            else:
                print("Downloading SentenceTransformer model: all-MiniLM-L6-v2 (one-time only)...")
                Path(_MODEL_CACHE_DIR).mkdir(parents=True, exist_ok=True)
                _local_embedding_model = SentenceTransformer("all-MiniLM-L6-v2", cache_folder=_MODEL_CACHE_DIR)
                # Save to named subfolder for fast future loads
                _local_embedding_model.save(str(cache_path))
                print(f"Model saved to cache: {cache_path}")
            print("SentenceTransformer loaded.")
        except ImportError:
            print("Warning: sentence-transformers is not installed. Engaging high-fidelity hash-vectorizer embedding fallback.")
            class DeterministicHashVectorizer:
                def encode(self, texts: List[str], convert_to_numpy: bool = True) -> np.ndarray:
                    dimension = 384
                    embeddings = []
                    for text in texts:
                        words = text.lower().split()
                        vector = np.zeros(dimension, dtype=np.float32)
                        for idx, word in enumerate(words):
                            h = sum(ord(c) * (31 ** i) for i, c in enumerate(word[:10])) % dimension
                            vector[h] += 1.0 / (math.log(idx + 2) + 0.1)
                        vector += 0.001 * np.arange(dimension, dtype=np.float32)
                        norm = np.linalg.norm(vector)
                        if norm > 0:
                            vector = vector / norm
                        embeddings.append(vector)
                    return np.array(embeddings, dtype=np.float32)
            _local_embedding_model = DeterministicHashVectorizer()
    return _local_embedding_model

def get_embeddings(texts: List[str], batch_size: int = 64) -> np.ndarray:
    """
    Generate dense embeddings for a list of texts using the local
    SentenceTransformer model (all-MiniLM-L6-v2).
    Uses batching for speed on larger corpora.
    xAI Grok does not provide an embeddings endpoint, so all dense
    vector representations are produced locally at zero cost.
    """
    model = get_local_embedding_model()
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        show_progress_bar=len(texts) > 50
    )
    return embeddings.astype(np.float32)

def extract_text_from_file(file_path: Path) -> str:
    """
    Extract clean plain text from PDF, TXT, MD, JSON, or DOCX files.
    DOCX files are parsed via python-docx (not raw binary read).
    """
    suffix = file_path.suffix.lower()

    if suffix in [".txt", ".md"]:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()

    elif suffix == ".pdf":
        if pypdf is None:
            print(f"Warning: pypdf not installed, skipping {file_path.name}.")
            return ""
        text = []
        with open(file_path, "rb") as f:
            reader = pypdf.PdfReader(f)
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text.append(page_text)
        return "\n".join(text)

    elif suffix in [".docx", ".doc"]:
        if docx is None:
            print(f"Warning: python-docx not installed, skipping {file_path.name}. "
                  f"Run: pip install python-docx")
            return ""
        try:
            document = docx.Document(str(file_path))
            paragraphs = [p.text for p in document.paragraphs if p.text.strip()]
            # Also extract text from tables
            table_texts = []
            for table in document.tables:
                for row in table.rows:
                    row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                    if row_text:
                        table_texts.append(row_text)
            all_text = paragraphs + table_texts
            return "\n".join(all_text)
        except Exception as e:
            print(f"Error reading DOCX {file_path.name}: {e}")
            return ""

    elif suffix == ".json":
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            data = json.load(f)
            if isinstance(data, dict):
                return json.dumps(data, indent=2)
            elif isinstance(data, list):
                return "\n".join([json.dumps(item) for item in data])
            return str(data)

    else:
        # Generic text fallback — skip known binary formats
        binary_suffixes = {".bin", ".pkl", ".exe", ".dll", ".zip", ".docm", ".pptx", ".xlsx"}
        if suffix in binary_suffixes:
            print(f"Skipping unsupported binary file: {file_path.name}")
            return ""
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                return f.read()
        except Exception:
            return ""

def create_chunks(text: str, doc_name: str) -> List[Dict[str, Any]]:
    """
    Split text into fixed-size chunks with overlap.
    """
    chunks = []
    chunk_size = config.CHUNK_SIZE
    overlap = config.CHUNK_OVERLAP
    
    if len(text) <= chunk_size:
        return [{
            "id": f"{doc_name}_0",
            "doc_name": doc_name,
            "text": text.strip(),
            "chunk_idx": 0
        }]
        
    start = 0
    chunk_idx = 0
    while start < len(text):
        end = start + chunk_size
        chunk_text = text[start:end]
        
        # Adjust chunk boundary to not split words mid-way if possible
        if end < len(text):
            last_space = chunk_text.rfind(' ')
            if last_space != -1 and last_space > chunk_size // 2:
                end = start + last_space
                chunk_text = text[start:end]
                
        chunks.append({
            "id": f"{doc_name}_{chunk_idx}",
            "doc_name": doc_name,
            "text": chunk_text.strip(),
            "chunk_idx": chunk_idx
        })
        
        start += (end - start) - overlap
        if start <= 0 or (end - start) - overlap <= 0: # Prevent infinite loop
            start = end
        chunk_idx += 1
        
    return chunks

def build_indices(chunks: List[Dict[str, Any]]):
    """
    Build and save FAISS (dense) and BM25 (sparse) indexes for the given chunks.
    """
    if not chunks:
        print("No chunks provided to build indices.")
        return
        
    print(f"Building indexes for {len(chunks)} chunks...")
    
    # 1. Dense Indexing (FAISS)
    texts = [c["text"] for c in chunks]
    embeddings = get_embeddings(texts)
    
    # Normalize vectors for cosine similarity
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    # Handle zero division
    norms[norms == 0] = 1.0
    normalized_embeddings = embeddings / norms
    
    # Create index directory if not exists
    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    
    if faiss is not None:
        dimension = normalized_embeddings.shape[1]
        faiss_index = faiss.IndexFlatIP(dimension)
        faiss_index.add(normalized_embeddings)
        faiss.write_index(faiss_index, str(config.INDEX_DIR / "faiss.bin"))
        print("Built and saved FAISS index.")
    else:
        # Save raw embeddings as pickle fallback for pure-Python vector search
        with open(config.INDEX_DIR / "embeddings.pkl", "wb") as f:
            pickle.dump(normalized_embeddings, f)
        print("Saved raw normalized embeddings (FAISS fallback).")
    
    # 2. Sparse Indexing (BM25)
    tokenized_corpus = [c["text"].lower().split() for c in chunks]
    bm25_index = BM25Okapi(tokenized_corpus)
    
    with open(config.INDEX_DIR / "bm25.pkl", "wb") as f:
        pickle.dump(bm25_index, f)
        
    with open(config.INDEX_DIR / "chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)
        
    print("Indexes built and saved successfully.")

def run_ingestion_pipeline():
    """
    Scan config.DOCUMENTS_DIR, ingest all files, chunk them, and build the indices.
    """
    all_chunks = []
    
    if not config.DOCUMENTS_DIR.exists():
        config.DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
        
    files = [p for p in config.DOCUMENTS_DIR.glob("*") if p.is_file()]
    
    if not files:
        print(f"No documents found in {config.DOCUMENTS_DIR}. Indexing empty.")
        return 0
        
    for file_path in files:
        print(f"Ingesting file: {file_path.name}")
        text = extract_text_from_file(file_path)
        if text.strip():
            chunks = create_chunks(text, file_path.name)
            all_chunks.extend(chunks)
            print(f"Generated {len(chunks)} chunks for {file_path.name}")
            
    if all_chunks:
        build_indices(all_chunks)
        
    return len(all_chunks)
