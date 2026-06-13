import os

import requests


def generate_search_query(user_prompt: str) -> str:
    """
    Use the local Ollama model to convert a user question into a concise
    search-engine query.
    """
    ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    system_prompt = (
        "You are a query formulation assistant. Analyse the user's prompt and "
        "extract a clean, concise search engine query (3-5 words) that would find "
        "the answer online. Output ONLY the search query text, with no explanations, "
        "no quotes, and no intro text."
    )

    response = requests.post(
        f"{ollama_url}/api/generate",
        json={
            "model": "llama3.2:3b",
            "prompt": user_prompt,
            "system": system_prompt,
            "stream": False,
            "options": {"num_ctx": 2048},
        },
        timeout=120,
    )
    response.raise_for_status()

    payload = response.json()
    return payload.get("response", "").strip()
