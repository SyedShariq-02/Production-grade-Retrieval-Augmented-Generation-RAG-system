"""Quick end-to-end RAG pipeline test."""
from backend.evaluation import run_rag_pipeline

tests = [
    "What is the latency SLA for TEYZIX CORE?",
    "What are the two modes of Hybrid Retrieval?",
    "What is Reciprocal Rank Fusion?",
    "What are the RAGAS evaluation metrics?",
]

for q in tests:
    print(f"\n{'='*60}")
    print(f"QUERY: {q}")
    print("="*60)
    payload, latencies = run_rag_pipeline(q)
    answer = payload["answer"]
    citations = payload["citations"]
    total_ms = latencies.get("total", 0)
    fallback = payload.get("fallback_used", False)

    print(f"ANSWER ({len(answer)} chars):\n{answer[:400]}")
    print(f"\nCITATIONS: {[c['doc_name'] for c in citations]}")
    print(f"LATENCY: {total_ms:.0f}ms | FALLBACK: {fallback}")
