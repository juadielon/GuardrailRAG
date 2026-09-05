import pytest
import requests
from utils.web_search import generate_search_query


def test_generate_search_query_success(mocker):
    mock_response = mocker.Mock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"response": "chromadb vector storage python"}
    mock_response.raise_for_status = mocker.Mock()

    mocker.patch("requests.post", return_value=mock_response)

    query = generate_search_query("How do I store embeddings in chromadb with python?")
    assert query == "chromadb vector storage python"


def test_generate_search_query_connection_error(mocker):
    mocker.patch("requests.post", side_effect=requests.RequestException("Connection refused"))

    result = generate_search_query("Tell me about Docker")
    assert "Error contacting Ollama backend" in result
    assert "Connection refused" in result


def test_generate_search_query_malformed_json(mocker):
    mock_response = mocker.Mock()
    mock_response.status_code = 200
    mock_response.json.side_effect = ValueError("Invalid JSON")
    mock_response.raise_for_status = mocker.Mock()

    mocker.patch("requests.post", return_value=mock_response)

    result = generate_search_query("Tell me about Docker")
    assert "Unexpected error during query generation" in result
