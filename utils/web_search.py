import os
import requests

from utils.config import (
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    OLLAMA_REQUEST_TIMEOUT,
    LLM_NUM_CTX,
)


def generate_search_query(user_prompt: str) -> str:
    """
    Use the local Ollama model to convert a user question into a concise
    search-engine query.
    """
    system_prompt = (
        "You are a query formulation assistant. Analyse the user's prompt and "
        "extract a clean, concise search engine query (3-5 words) that would find "
        "the answer online. Output ONLY the search query text, with no explanations, "
        "no quotes, and no intro text."
    )

    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={
                "model": OLLAMA_MODEL,
                "prompt": user_prompt,
                "system": system_prompt,
                "stream": False,
                "options": {"num_ctx": LLM_NUM_CTX},
            },
            timeout=OLLAMA_REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        payload = response.json()
        return payload.get("response", "").strip()
    except requests.RequestException as err:
        return f"Error contacting Ollama backend for query generation: {err}"
    except Exception as err:
        return f"Unexpected error during query generation: {err}"
