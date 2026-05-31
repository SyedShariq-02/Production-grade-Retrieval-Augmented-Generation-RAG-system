from typing import List, Dict, Any, Tuple
from backend import config

# Global cache for the Cross-Encoder model
_reranker_model = None

def get_reranker_model():
    global _reranker_model
    if _reranker_model is None:
        try:
            from sentence_transformers import CrossEncoder
            print(f"Loading CrossEncoder model: {config.RERANKER_MODEL}...")
            _reranker_model = CrossEncoder(config.RERANKER_MODEL)
            print("CrossEncoder model loaded successfully.")
        except Exception as e:
            print(f"Failed to load CrossEncoder model: {e}")
            _reranker_model = "FAILED"
    return _reranker_model

def rerank_chunks(query: str, chunks: List[Dict[str, Any]], top_k: int = None) -> List[Dict[str, Any]]:
    """
    Rerank candidate chunks against the query using a SentenceTransformers CrossEncoder model.
    """
    if not chunks:
        return []
        
    if top_k is None:
        top_k = config.RERANK_TOP_K
        
    model = get_reranker_model()
    
    # Handle failure/fallback mode
    if model == "FAILED" or model is None:
        print("CrossEncoder model unavailable, falling back to RRF score ranking.")
        # Chunks are already sorted by RRF score descending in the hybrid retrieval stage
        return chunks[:top_k]
        
    try:
        # Prepare pairs: (query, chunk_text)
        pairs = [(query, chunk["text"]) for chunk in chunks]
        
        # Predict pairwise relevance scores
        scores = model.predict(pairs)
        
        # Attach scores to chunks
        for idx, score in enumerate(scores):
            chunks[idx]["rerank_score"] = float(score)
            
        # Re-sort chunks by cross-encoder score descending
        sorted_chunks = sorted(chunks, key=lambda c: c["rerank_score"], reverse=True)
        
        return sorted_chunks[:top_k]
    except Exception as e:
        print(f"Error during CrossEncoder reranking: {e}. Falling back to RRF ranking.")
        return chunks[:top_k]
