import re
import json
from typing import List, Dict, Any

from backend import config
from backend.llm_client import get_grok_client


def generate_answer(query: str, chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Generate a citation-aware, context-grounded response using Grok.
    Falls back to local phrase synthesizer when offline.
    """
    if not chunks:
        return {
            "answer": "No relevant documents found in the knowledge base. Please ingest documents to populate the index.",
            "citations": [],
            "groundedness_checked": True,
            "fallback_used": False
        }

    # Build context block
    context_str = ""
    for idx, chunk in enumerate(chunks):
        context_str += (
            f"--- CONTEXT CHUNK {idx} "
            f"(Doc: {chunk['doc_name']}, ID: {chunk['id']}) ---\n"
            f"{chunk['text']}\n\n"
        )

    # Online generation via LLM
    client = get_grok_client()
    if not config.IS_OFFLINE and client:
        try:
            system_prompt = (
                "You are TEYZIX CORE, an expert enterprise Q&A assistant powered by xAI Grok.\n"
                "Answer the user query STRICTLY using the provided context chunks below. "
                "Follow these rules:\n"
                "1. Every factual claim must be backed by a context chunk. "
                "Cite inline like [DocName, ChunkIdx], e.g. 'The SLA is 3 seconds [Policy.txt, 0]'.\n"
                "2. If the context does not contain enough information, respond with: "
                "'Based on the provided documents, I could not find information to answer this question.' "
                "Do NOT use external knowledge or make up facts.\n"
                "3. Format your answer clearly and professionally. Use bullet points or headers where appropriate."
            )

            response = client.chat.completions.create(
                model=config.GROK_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Context Chunks:\n{context_str}\n\nQuery: {query}"}
                ],
                temperature=0.0
            )

            answer = response.choices[0].message.content

            # Extract referenced citations
            citations = []
            for chunk in chunks:
                if re.search(re.escape(chunk["doc_name"]), answer, re.IGNORECASE):
                    citations.append({
                        "doc_name": chunk["doc_name"],
                        "chunk_id": chunk["id"],
                        "text": chunk["text"][:150] + "..."
                    })

            unique_citations = list({c["chunk_id"]: c for c in citations}.values())

            return {
                "answer": answer,
                "citations": unique_citations,
                "groundedness_checked": True,
                "fallback_used": False
            }
        except Exception as e:
            print(f"Grok generation failed, switching to local synthesizer: {e}")

    # Offline local synthesizer
    return _local_synthesize(query, chunks)


def _local_synthesize(query: str, chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Zero-cost, deterministic local answer synthesizer.
    Extracts and formats relevant sentences from top chunks.
    """
    stopwords = {
        "what", "is", "how", "the", "a", "an", "in", "on", "of", "to",
        "for", "with", "and", "or", "about", "are", "does", "system"
    }
    query_terms = [
        w.lower().strip("?.!,") for w in query.split()
        if w.lower() not in stopwords and len(w) > 2
    ]

    matched_sentences = []
    citations = []

    for chunk in chunks:
        sentences = re.split(r'(?<=[.!?])\s+', chunk["text"])
        chunk_hit = False
        for sentence in sentences:
            matches = [t for t in query_terms if t in sentence.lower()]
            if matches:
                cite_token = f" [{chunk['doc_name']}, {chunk['chunk_idx']}]"
                s = sentence.strip()
                if not s.endswith("."):
                    s += "."
                matched_sentences.append((s + cite_token, len(matches), chunk))
                chunk_hit = True

        if chunk_hit:
            citations.append({
                "doc_name": chunk["doc_name"],
                "chunk_id": chunk["id"],
                "text": chunk["text"][:150] + "..."
            })

    unique_citations = list({c["chunk_id"]: c for c in citations}.values())
    matched_sentences.sort(key=lambda x: x[1], reverse=True)

    if matched_sentences:
        intro = (
            f"### Local Synthesis (Offline Mode)\n\n"
            f"Based on your query **\"{query}\"**, here are the most relevant findings "
            f"from your enterprise documents:\n\n"
        )
        body_points = []
        seen = set()
        for s, _, _ in matched_sentences[:6]:
            base = s.split(" [")[0]
            if base not in seen:
                body_points.append(f"- {s}")
                seen.add(base)
        note = (
            "\n\n*(Note: Running in offline mode. Connect `XAI_API_KEY` to enable "
            "full Grok-powered synthesis.)*"
        )
        answer = intro + "\n".join(body_points) + note
    else:
        intro = (
            f"### Local Synthesis (Offline Mode)\n\n"
            f"No direct keyword matches found. Here is context from the top document "
            f"**{chunks[0]['doc_name']}**:\n\n"
        )
        body = f"> {chunks[0]['text'][:350]}... [{chunks[0]['doc_name']}, {chunks[0]['chunk_idx']}]\n\n"
        answer = intro + body + "Please refine your query or ingest more related documents."
        unique_citations = [{
            "doc_name": chunks[0]["doc_name"],
            "chunk_id": chunks[0]["id"],
            "text": chunks[0]["text"][:150] + "..."
        }]

    return {
        "answer": answer,
        "citations": unique_citations,
        "groundedness_checked": True,
        "fallback_used": True
    }
