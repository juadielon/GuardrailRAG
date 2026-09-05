import base64
import os
import re
import requests
import xml.etree.ElementTree as ET
from typing import List, Dict
from urllib.parse import quote_plus, urlparse
from bs4 import BeautifulSoup

from utils.config import (
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    OLLAMA_REQUEST_TIMEOUT,
    LLM_NUM_CTX,
    REQUEST_TIMEOUT,
)

NEWS_KEYWORDS = {
    "release", "released", "launch", "launched", "announce", "announced",
    "news", "this month", "this week", "today", "yesterday", "recently",
    "latest", "new", "upcoming", "update", "current",
}


def clean_user_query(query: str) -> str:
    """
    Clean conversational filler, question words, and normalize entities directly
    from the user prompt without relying on LLM generation.
    """
    q = query.strip()
    # Normalize common multi-word entities
    q = re.sub(r"\bopen\s+ai\b", "OpenAI", q, flags=re.IGNORECASE)
    q = q.rstrip("?!.,;").strip()

    # Strip conversational prefixes
    prefixes = [
        r"^(can\s+you\s+)?(please\s+)?(tell\s+me\s+)?(what|which)\s+(model|models|product|products|tool|tools)\s+(was|were|has\s+been|is|are)\s+(released|announced|launched)\s+(by|from)\s+",
        r"^(can\s+you\s+)?(please\s+)?(tell\s+me\s+)?(what|which|who|where|when|why|how)\s+(\w+\s+)?",
        r"^(can\s+you\s+)?(please\s+)?(tell\s+me\s+about|find\s+out\s+about|look\s+up|search\s+for|search\s+online\s+for)\s+",
    ]
    for prefix in prefixes:
        m = re.match(prefix, q, flags=re.IGNORECASE)
        if m:
            matched = m.group(0).lower()
            remainder = q[len(m.group(0)):].strip()
            if "model" in matched and ("release" in matched or "launch" in matched or "announce" in matched):
                q = f"{remainder} model release"
            else:
                q = remainder
            break

    return q.strip() or query.strip()


def generate_search_query(user_prompt: str) -> str:
    """
    Extract a concise, accurate search query from the user's prompt.
    Applies strict entity validation to reject hallucinations from small LLMs.
    """
    cleaned_query = clean_user_query(user_prompt)

    # Extract substantive entity words (>= 3 chars, not stopwords) from user prompt
    stopwords = {
        "what", "which", "when", "where", "who", "whom", "this", "that", "these",
        "those", "with", "from", "have", "been", "were", "will", "would", "could",
        "should", "tell", "please", "about", "your", "mine", "some", "more",
    }
    prompt_words = {
        w.lower()
        for w in re.findall(r"\b[a-zA-Z0-9_-]+\b", user_prompt)
        if len(w) >= 3 and w.lower() not in stopwords
    }

    system_prompt = (
        "You are a search query optimizer. Given the user's question, output a concise search query (3 to 6 words) "
        "containing ONLY the key subjects from the question.\n"
        "RULES:\n"
        "1. Never invent or introduce brand names, companies, or entities not mentioned in the question.\n"
        "2. Retain exact names (e.g. OpenAI, Python, Docker).\n"
        "3. Output ONLY the query, no explanations, no quotes."
    )

    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={
                "model": OLLAMA_MODEL,
                "prompt": f"User question: {user_prompt}\nSearch query:",
                "system": system_prompt,
                "stream": False,
                "options": {"num_ctx": 1024, "temperature": 0.0},
            },
            timeout=OLLAMA_REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        payload = response.json()
        query = payload.get("response", "").strip()

        # Strip surrounding quotes if present
        if (query.startswith('"') and query.endswith('"')) or (query.startswith("'") and query.endswith("'")):
            query = query[1:-1].strip()

        # Guardrail: Check whether the LLM output retains significant words from user prompt
        llm_words = {w.lower() for w in re.findall(r"\b[a-zA-Z0-9_-]+\b", query)}
        overlap = prompt_words.intersection(llm_words)

        # If LLM hallucinated unrelated entities (zero overlap with prompt entities), reject it
        if prompt_words and not overlap:
            return cleaned_query

        return query or cleaned_query
    except Exception:
        # Fallback to rule-based cleaned query
        return cleaned_query


def _search_google_news(query: str, max_results: int = 4) -> List[Dict[str, str]]:
    """
    Search Google News RSS feed for real-time news articles, publication dates, and sources.
    """
    url = f"https://news.google.com/rss/search?q={quote_plus(query)}&hl=en-US&gl=US&ceid=US:en"
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    response = requests.get(url, headers=headers, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()

    results = []
    root = ET.fromstring(response.content)
    for item in root.findall(".//item")[:max_results]:
        title = item.findtext("title") or ""
        link = item.findtext("link") or ""
        pub = item.findtext("pubDate") or ""
        source_elem = item.find("source")
        source_name = source_elem.text if source_elem is not None and source_elem.text else "News"

        snippet = f"{title} (Published: {pub})" if pub else title

        if title:
            results.append({
                "title": title,
                "site": source_name,
                "link": link,
                "snippet": snippet,
            })

    return results


def _search_bing(query: str, max_results: int = 4) -> List[Dict[str, str]]:
    """Search Bing without API keys and extract real URLs, domains, and snippets."""
    url = "https://www.bing.com/search"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "en-US,en;q=0.9",
    }
    response = requests.get(url, params={"q": query, "setlang": "en-US"}, headers=headers, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")
    results = []

    for li in soup.find_all("li", class_="b_algo"):
        h2 = li.find("h2")
        p = li.find("p") or li.find("div", class_="b_caption")
        if not (h2 and h2.find("a")):
            continue

        a = h2.find("a")
        href = a.get("href", "")
        # Resolve Bing redirect URL if present
        real_url = href
        if "bing.com/ck/a?" in href and "&u=a1" in href:
            try:
                u_part = href.split("&u=a1")[1].split("&")[0]
                padded = u_part + "=" * (-len(u_part) % 4)
                real_url = base64.b64decode(padded).decode("utf-8", errors="ignore")
            except Exception:
                real_url = href

        try:
            site = urlparse(real_url).netloc or "web"
        except Exception:
            site = "web"

        title = a.get_text(strip=True)
        snippet = p.get_text(strip=True) if p else ""

        if title and snippet:
            results.append({
                "title": title,
                "site": site,
                "link": real_url,
                "snippet": snippet,
            })

        if len(results) >= max_results:
            break

    return results


def _search_wikipedia(query: str, max_results: int = 3) -> List[Dict[str, str]]:
    """Search Wikipedia API as a reliable knowledge-base fallback."""
    url = "https://en.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "list": "search",
        "srsearch": query,
        "utf8": "1",
        "format": "json",
    }
    headers = {"User-Agent": "GuardrailRAG/1.0 (privacy-assistant)"}
    response = requests.get(url, params=params, headers=headers, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()

    data = response.json()
    items = data.get("query", {}).get("search", [])
    results = []

    for item in items[:max_results]:
        raw_snippet = item.get("snippet", "")
        snippet = BeautifulSoup(raw_snippet, "html.parser").get_text(strip=True)
        title = item.get("title", "")
        link = f"https://en.wikipedia.org/wiki/{quote_plus(title)}"

        if title and snippet:
            results.append({
                "title": title,
                "site": "en.wikipedia.org",
                "link": link,
                "snippet": snippet,
            })

    return results


def perform_web_search(query: str, max_results: int = 4) -> List[Dict[str, str]]:
    """
    Perform a targeted web search. Automatically checks real-time news sources
    for release/announcement/recent queries, and supplements with web/wiki results.
    """
    clean_query = query.strip()
    if not clean_query:
        return []

    results = []
    lower_q = clean_query.lower()

    # 1. Check if this query is asking about news, releases, or recent updates
    is_news_query = any(k in lower_q for k in NEWS_KEYWORDS)

    if is_news_query:
        try:
            news_results = _search_google_news(clean_query, max_results=max_results)
            results.extend(news_results)
        except Exception:
            pass

    # 2. If we need more results, query general web search
    if len(results) < max_results:
        try:
            web_results = _search_bing(clean_query, max_results=max_results - len(results))
            # Deduplicate by title or link
            seen_titles = {r["title"].lower() for r in results}
            for wr in web_results:
                if wr["title"].lower() not in seen_titles:
                    results.append(wr)
                    seen_titles.add(wr["title"].lower())
        except Exception:
            pass

    # 3. If still below requested count, supplement with Wikipedia
    if len(results) < max_results:
        try:
            wiki_results = _search_wikipedia(clean_query, max_results=max_results - len(results))
            seen_titles = {r["title"].lower() for r in results}
            for wir in wiki_results:
                if wir["title"].lower() not in seen_titles:
                    results.append(wir)
                    seen_titles.add(wir["title"].lower())
        except Exception:
            pass

    return results[:max_results]


def format_search_results(results: List[Dict[str, str]]) -> str:
    """
    Format search results into a clean context block for prompt synthesis.
    """
    if not results:
        return "No relevant web search results found."

    formatted = []
    for idx, item in enumerate(results, start=1):
        title = item.get("title", "Untitled")
        site = item.get("site", "web")
        snippet = item.get("snippet", "")
        link = item.get("link", "")
        formatted.append(f"[{idx}] {title} (Source: {site})\nSummary: {snippet}\nLink: {link}")

    return "\n\n".join(formatted)
