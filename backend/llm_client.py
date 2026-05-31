from functools import lru_cache

from backend import config


@lru_cache(maxsize=1)
def get_grok_client():
    """Return an OpenAI-compatible LLM client (xAI or Groq), or None when offline."""
    if config.IS_OFFLINE:
        return None

    try:
        from openai import OpenAI
    except ImportError:
        print("OpenAI SDK is not installed; LLM client disabled and local fallback will be used.")
        return None

    return OpenAI(
        api_key=config.XAI_API_KEY,
        base_url=config.XAI_BASE_URL,
        timeout=config.XAI_TIMEOUT_SECONDS,
    )


@lru_cache(maxsize=1)
def get_fast_client():
    """
    Return a client with a short timeout (10s) for quick classification tasks
    (security guardrails, query processor). Falls back to None gracefully.
    """
    if config.IS_OFFLINE:
        return None

    try:
        from openai import OpenAI
    except ImportError:
        return None

    return OpenAI(
        api_key=config.XAI_API_KEY,
        base_url=config.XAI_BASE_URL,
        timeout=config.LLM_FAST_TIMEOUT_SECONDS,
    )
