import json
from typing import List, Dict, Any

from backend import config
from backend.llm_client import get_fast_client

def process_query(query: str) -> Dict[str, Any]:
    """
    Rewrite, expand, and decompose the query using the Grok LLM.
    Returns:
        {
            "original_query": str,
            "rewritten_query": str,
            "expanded_queries": List[str],
            "sub_queries": List[str],
            "is_compound": bool
        }
    """
    client = get_fast_client()
    if not config.IS_OFFLINE and client:
        try:
            system_prompt = (
                "You are an expert Query Understanding and Expansion engine for an enterprise RAG system.\n"
                "Your job is to analyze the input query and return a structured JSON object containing:\n"
                "1. 'rewritten_query': A clarified, grammatically complete version of the query maximizing retrieval signal.\n"
                "2. 'expanded_queries': Exactly 3 alternative search variations (using synonyms, technical terms, related concepts) to expand the retrieval coverage.\n"
                "3. 'sub_queries': A list of simpler, focused sub-queries if the original is compound/multi-intent. If single intent, return a list containing just the rewritten query.\n"
                "4. 'is_compound': A boolean indicating if the query asks multiple distinct questions.\n"
                "Provide ONLY valid JSON, with no markdown code blocks."
            )

            response = client.chat.completions.create(
                model=config.GROK_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Analyze this query: \"{query}\""}
                ],
                temperature=0.0,
                response_format={"type": "json_object"}
            )

            result = json.loads(response.choices[0].message.content)
            return {
                "original_query": query,
                "rewritten_query": result.get("rewritten_query", query),
                "expanded_queries": result.get("expanded_queries", [query]),
                "sub_queries": result.get("sub_queries", [query]),
                "is_compound": result.get("is_compound", False)
            }
        except Exception as e:
            print(f"Grok query processor failed, using heuristic fallback: {e}")

    return heuristic_process_query(query)


def heuristic_process_query(query: str) -> Dict[str, Any]:
    """
    Smart rule-based fallback for query processing when offline or Grok is unavailable.
    """
    clean_query = query.strip()

    # 1. Rewrite: strip conversational filler phrases
    rewritten = clean_query
    prefixes_to_strip = [
        "can you tell me", "please search for", "i want to know",
        "could you explain", "what is", "how do I", "find information on"
    ]
    for prefix in prefixes_to_strip:
        if rewritten.lower().startswith(prefix):
            rewritten = rewritten[len(prefix):].strip("?., ")
            break

    # 2. Decompose on conjunction words
    sub_queries = []
    is_compound = False
    for delimiter in [" and ", " as well as ", " also ", " and also "]:
        if delimiter in clean_query.lower():
            parts = clean_query.lower().split(delimiter)
            sub_queries = [p.strip().capitalize() for p in parts if len(p.strip()) > 3]
            is_compound = True
            break
    if not sub_queries:
        sub_queries = [clean_query]

    # 3. Simple keyword expansions
    words = clean_query.split()
    stopwords = {"the", "a", "an", "is", "are", "of", "in", "to", "for", "with", "on", "at", "by"}
    if len(words) > 1:
        keywords = [w for w in words if w.lower() not in stopwords]
        expanded_queries = [
            " ".join(keywords),
            f"{clean_query} architecture detail",
            f"{words[-1]} implementation"
        ]
    else:
        expanded_queries = [
            f"{clean_query} overview",
            f"{clean_query} documentation",
            f"definition of {clean_query}"
        ]

    return {
        "original_query": clean_query,
        "rewritten_query": rewritten if rewritten else clean_query,
        "expanded_queries": expanded_queries[:3],
        "sub_queries": sub_queries,
        "is_compound": is_compound
    }
