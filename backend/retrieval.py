import pickle
import math
from pathlib import Path
from typing import List, Dict, Any, Tuple
import numpy as np

try:
    import faiss
except ImportError:
    faiss = None

from backend import config
from backend.ingestion import get_embeddings

# Global caches to avoid reloading files on every query
_faiss_index = None
_embeddings = None
_bm25_index = None
_chunks = None

def load_indices() -> Tuple[Any, Any, List[Dict[str, Any]], Any]:
    """
    Load FAISS and BM25 indices plus chunks from disk. Caches indices in memory.
    Supports pure-Python fallback if faiss is not installed.
    """
    global _faiss_index, _bm25_index, _chunks, _embeddings
    
    # Check files
    faiss_path = config.INDEX_DIR / "faiss.bin"
    embeddings_path = config.INDEX_DIR / "embeddings.pkl"
    bm25_path = config.INDEX_DIR / "bm25.pkl"
    chunks_path = config.INDEX_DIR / "chunks.pkl"
    
    if not (bm25_path.exists() and chunks_path.exists()):
        # Mandatory parts missing
        return None, None, [], None
        
    try:
        # Load Dense representation (FAISS or Pickle fallback)
        if faiss is not None and faiss_path.exists():
            if _faiss_index is None:
                _faiss_index = faiss.read_index(str(faiss_path))
        elif embeddings_path.exists():
            if _embeddings is None:
                with open(embeddings_path, "rb") as f:
                    _embeddings = pickle.load(f)
                    
        # Load Sparse representation
        if _bm25_index is None:
            with open(bm25_path, "rb") as f:
                _bm25_index = pickle.load(f)
                
        # Load raw chunks
        if _chunks is None:
            with open(chunks_path, "rb") as f:
                _chunks = pickle.load(f)
    except Exception as e:
        print(f"Error loading indices from disk: {e}")
        return None, None, [], None
        
    return _faiss_index, _bm25_index, _chunks, _embeddings

def clear_index_cache():
    """
    Clear in-memory cache of indices. Used after reindexing.
    """
    global _faiss_index, _bm25_index, _chunks, _embeddings
    _faiss_index = None
    _embeddings = None
    _bm25_index = None
    _chunks = None

def reciprocal_rank_fusion(
    dense_results: List[Tuple[int, float]], 
    sparse_results: List[Tuple[int, float]], 
    chunks: List[Dict[str, Any]],
    k: int = 60
) -> List[Dict[str, Any]]:
    """
    Merge dense and sparse search rankings using Reciprocal Rank Fusion (RRF).
    RRF score formula: score(d) = sum over r of 1 / (k + rank_r(d))
    """
    rrf_scores = {}
    
    # Rank dictionaries tracking the rank (1-indexed) of each chunk index
    dense_ranks = {chunk_idx: rank + 1 for rank, (chunk_idx, _) in enumerate(dense_results)}
    sparse_ranks = {chunk_idx: rank + 1 for rank, (chunk_idx, _) in enumerate(sparse_results)}
    
    # All candidate chunk indices
    all_candidates = set(dense_ranks.keys()).union(set(sparse_ranks.keys()))
    
    for chunk_idx in all_candidates:
        score = 0.0
        
        # Dense contribution
        if chunk_idx in dense_ranks:
            score += 1.0 / (k + dense_ranks[chunk_idx])
            
        # Sparse contribution
        if chunk_idx in sparse_ranks:
            score += 1.0 / (k + sparse_ranks[chunk_idx])
            
        rrf_scores[chunk_idx] = {
            "rrf_score": score,
            "dense_rank": dense_ranks.get(chunk_idx, None),
            "sparse_rank": sparse_ranks.get(chunk_idx, None)
        }
        
    # Sort candidates by fused RRF score descending
    sorted_candidates = sorted(rrf_scores.items(), key=lambda item: item[1]["rrf_score"], reverse=True)
    
    fused_results = []
    for chunk_idx, scoring_info in sorted_candidates:
        # Shallow copy of the chunk, enriching it with RRF scoring details
        chunk_data = chunks[chunk_idx].copy()
        chunk_data["rrf_score"] = scoring_info["rrf_score"]
        chunk_data["dense_rank"] = scoring_info["dense_rank"]
        chunk_data["sparse_rank"] = scoring_info["sparse_rank"]
        fused_results.append(chunk_data)
        
    return fused_results

def retrieve_hybrid(query: str, top_k: int = None) -> List[Dict[str, Any]]:
    """
    Perform dense (FAISS) + sparse (BM25) hybrid retrieval and RRF merge.
    """
    if top_k is None:
        top_k = config.RETRIEVAL_TOP_K
        
    faiss_idx, bm25_idx, chunks, local_embs = load_indices()
    
    if not chunks or bm25_idx is None or (faiss_idx is None and local_embs is None):
        print("Indices are empty or not loaded. Returning empty retrieval results.")
        return []
        
    # 1. Dense Retrieval
    query_emb = get_embeddings([query])[0]
    # Normalize for cosine similarity (Inner Product)
    query_norm = np.linalg.norm(query_emb)
    if query_norm > 0:
        query_emb = query_emb / query_norm
        
    search_k = min(len(chunks), top_k * 2)
    dense_results = []
    
    if faiss_idx is not None and faiss is not None:
        # Standard FAISS index search
        query_emb_expanded = np.expand_dims(query_emb, axis=0)
        dense_scores, dense_indices = faiss_idx.search(query_emb_expanded, search_k)
        for idx, score in zip(dense_indices[0], dense_scores[0]):
            if idx != -1:
                dense_results.append((int(idx), float(score)))
    elif local_embs is not None:
        # High-fidelity Pure-Python vector search using Numpy dot-products
        scores = np.dot(local_embs, query_emb)
        sorted_indices = np.argsort(scores)[::-1]
        for rank in range(search_k):
            idx = int(sorted_indices[rank])
            dense_results.append((idx, float(scores[idx])))
            
    # 2. Sparse Retrieval (BM25)
    tokenized_query = query.lower().split()
    bm25_scores = bm25_idx.get_scores(tokenized_query)
    
    # Sort indices by BM25 score descending
    sorted_bm25_indices = np.argsort(bm25_scores)[::-1]
    
    sparse_results = []
    for rank in range(search_k):
        chunk_idx = int(sorted_bm25_indices[rank])
        score = float(bm25_scores[chunk_idx])
        if score > 0: # Only include chunks with positive keyword match
            sparse_results.append((chunk_idx, score))
            
    # 3. Reciprocal Rank Fusion
    fused_chunks = reciprocal_rank_fusion(dense_results, sparse_results, chunks, k=config.RRF_K)
    
    return fused_chunks[:top_k]
