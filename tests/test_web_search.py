import pytest
import requests
from utils.web_search import (
    clean_user_query,
    generate_search_query,
    perform_web_search,
    format_search_results,
    _search_google_news,
)


def test_clean_user_query():
    assert "OpenAI" in clean_user_query("what model was released by open ai this month?")
    assert "model release" in clean_user_query("what model was released by open ai this month?")
    assert clean_user_query("what is Python?") == "Python"
    assert clean_user_query("tell me about Docker") == "Docker"


def test_generate_search_query_success(mocker):
    mock_response = mocker.Mock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"response": "chromadb vector storage python"}
    mock_response.raise_for_status = mocker.Mock()

    mocker.patch("requests.post", return_value=mock_response)

    query = generate_search_query("How do I store embeddings in chromadb with python?")
    assert query == "chromadb vector storage python"


def test_generate_search_query_strips_quotes(mocker):
    mock_response = mocker.Mock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"response": '"ollama docker deployment"'}
    mock_response.raise_for_status = mocker.Mock()

    mocker.patch("requests.post", return_value=mock_response)

    query = generate_search_query("How to deploy Ollama with docker?")
    assert query == "ollama docker deployment"


def test_generate_search_query_rejects_hallucinations(mocker):
    # LLM hallucinates "Intel" or "Xiaomi" when asked about OpenAI
    mock_response = mocker.Mock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"response": "Intel processor download"}
    mock_response.raise_for_status = mocker.Mock()

    mocker.patch("requests.post", return_value=mock_response)

    user_query = "what model was released by open ai this month?"
    query = generate_search_query(user_query)
    # Hallucinated "Intel" must be rejected, and query must fall back to cleaned query with OpenAI
    assert "Intel" not in query
    assert "OpenAI" in query


def test_generate_search_query_connection_error_fallback(mocker):
    mocker.patch("requests.post", side_effect=requests.RequestException("Connection refused"))

    user_query = "Tell me about Docker"
    result = generate_search_query(user_query)
    assert "Docker" in result


def test_perform_web_search_empty():
    assert perform_web_search("") == []
    assert perform_web_search("   ") == []


def test_perform_web_search_news_detection(mocker):
    mock_news = [
        {"title": "OpenAI Releases New Model", "site": "TechNews", "link": "https://news.example.com", "snippet": "A new AI model."}
    ]
    mocker.patch("utils.web_search._search_google_news", return_value=mock_news)
    mocker.patch("utils.web_search._search_bing", return_value=[])

    results = perform_web_search("what model was released by OpenAI this month?", max_results=2)
    assert len(results) >= 1
    assert results[0]["title"] == "OpenAI Releases New Model"
    assert results[0]["site"] == "TechNews"


def test_perform_web_search_success(mocker):
    mock_html = """
    <html>
        <body>
            <ol>
                <li class="b_algo">
                    <h2><a href="https://example.com/item1">Example Result 1</a></h2>
                    <p>This is the first search snippet description.</p>
                </li>
                <li class="b_algo">
                    <h2><a href="https://example.com/item2">Example Result 2</a></h2>
                    <p>This is the second search snippet description.</p>
                </li>
            </ol>
        </body>
    </html>
    """
    mock_resp = mocker.Mock()
    mock_resp.status_code = 200
    mock_resp.text = mock_html
    mock_resp.raise_for_status = mocker.Mock()

    mocker.patch("requests.get", return_value=mock_resp)

    results = perform_web_search("python chromadb", max_results=2)
    assert len(results) == 2
    assert results[0]["title"] == "Example Result 1"
    assert results[0]["link"] == "https://example.com/item1"
    assert results[0]["site"] == "example.com"
    assert "first search snippet" in results[0]["snippet"]


def test_perform_web_search_fallback_to_wiki(mocker):
    # Mock Bing failing and Wikipedia succeeding
    bing_error = mocker.Mock(side_effect=requests.RequestException("Bing down"))
    mock_wiki_resp = mocker.Mock()
    mock_wiki_resp.status_code = 200
    mock_wiki_resp.json.return_value = {
        "query": {
            "search": [
                {"title": "Python Language", "snippet": "A general-purpose programming language."}
            ]
        }
    }
    mock_wiki_resp.raise_for_status = mocker.Mock()

    mocker.patch("utils.web_search._search_bing", side_effect=bing_error)
    mocker.patch("requests.get", return_value=mock_wiki_resp)

    results = perform_web_search("python", max_results=1)
    assert len(results) == 1
    assert results[0]["title"] == "Python Language"
    assert results[0]["site"] == "en.wikipedia.org"
    assert "programming language" in results[0]["snippet"]


def test_format_search_results():
    items = [
        {"title": "Doc 1", "site": "example.com", "snippet": "Snippet 1", "link": "https://example.com/1"},
        {"title": "Doc 2", "site": "docs.python.org", "snippet": "Snippet 2", "link": "https://example.com/2"},
    ]
    formatted = format_search_results(items)
    assert "[1] Doc 1" in formatted
    assert "(Source: example.com)" in formatted
    assert "Summary: Snippet 1" in formatted
    assert "Link: https://example.com/1" in formatted
    assert "[2] Doc 2" in formatted
    assert "(Source: docs.python.org)" in formatted


def test_format_search_results_empty():
    assert format_search_results([]) == "No relevant web search results found."


