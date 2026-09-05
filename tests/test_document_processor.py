import os
import pytest
from utils.document_processor import (
    validate_url,
    validate_local_path,
    ingest_source,
    ingest_file_content,
)


class DummyMockEmbeddings:
    """Mock embeddings to allow running tests quickly without loading Torch or HF models."""
    def embed_documents(self, texts):
        return [[0.1] * 384 for _ in texts]

    def embed_query(self, text):
        return [0.1] * 384


def test_validate_url_valid():
    assert validate_url("https://www.example.com") is True
    assert validate_url("http://example.com/docs/page.html") is True


def test_validate_url_invalid_scheme():
    assert validate_url("ftp://example.com") is False
    assert validate_url("file:///etc/passwd") is False
    assert validate_url("javascript:alert(1)") is False


def test_validate_url_ssrf_rejections():
    # Loopback
    assert validate_url("http://127.0.0.1:8000") is False
    assert validate_url("http://localhost:8501") is False

    # Private IPv4 ranges
    assert validate_url("http://10.0.0.1/admin") is False
    assert validate_url("http://192.168.1.1/router") is False
    assert validate_url("http://172.16.0.1/secret") is False

    # Link-local / Cloud metadata
    assert validate_url("http://169.254.169.254/latest/meta-data") is False


def test_validate_local_path_valid(tmp_path):
    sample_file = tmp_path / "sample.txt"
    sample_file.write_text("Hello world", encoding="utf-8")

    resolved = validate_local_path(str(sample_file))
    assert os.path.exists(resolved)
    assert resolved == str(sample_file.resolve())


def test_validate_local_path_not_found(tmp_path):
    missing_file = tmp_path / "nonexistent.txt"
    with pytest.raises(FileNotFoundError):
        validate_local_path(str(missing_file))


def test_validate_local_path_outside_allowed_base(tmp_path):
    base_dir = tmp_path / "allowed_dir"
    base_dir.mkdir()
    outside_file = tmp_path / "secret.txt"
    outside_file.write_text("classified", encoding="utf-8")

    with pytest.raises(PermissionError):
        validate_local_path(str(outside_file), allowed_base=str(base_dir))


def test_validate_local_path_directory(tmp_path):
    sub_dir = tmp_path / "a_directory"
    sub_dir.mkdir()
    with pytest.raises(ValueError):
        validate_local_path(str(sub_dir))


def test_ingest_source_local_file(tmp_path, mocker):
    doc_path = tmp_path / "sample_doc.txt"
    text_content = "GuardrailRAG is a local Retrieval-Augmented Generation assistant. " * 30
    doc_path.write_text(text_content, encoding="utf-8")

    mock_chroma_instance = mocker.Mock()
    mock_chroma_cls = mocker.patch("langchain_chroma.Chroma", return_value=mock_chroma_instance)

    persist_dir = str(tmp_path / "test_chroma")
    result = ingest_source(
        source_input=str(doc_path),
        is_url=False,
        persist_dir=persist_dir,
        embeddings_instance=DummyMockEmbeddings(),
    )

    assert "Successfully ingested" in result
    assert "sample_doc.txt" in result
    mock_chroma_cls.assert_called_once()
    assert mock_chroma_instance.add_texts.called
    args, kwargs = mock_chroma_instance.add_texts.call_args
    assert "texts" in kwargs
    assert "metadatas" in kwargs
    assert kwargs["metadatas"][0]["source"] == "sample_doc.txt"


def test_ingest_source_url(tmp_path, mocker):
    mock_html = """
    <html>
        <head><title>Test Page</title><script>var x = 1;</script></head>
        <body>
            <style>.hide { display: none; }</style>
            <h1>GuardrailRAG Overview</h1>
            <p>This is extracted web content for testing vector ingestion.</p>
        </body>
    </html>
    """

    mock_response = mocker.Mock()
    mock_response.status_code = 200
    mock_response.text = mock_html
    mock_response.raise_for_status = mocker.Mock()

    mocker.patch("requests.get", return_value=mock_response)
    mocker.patch("utils.document_processor.validate_url", return_value=True)

    mock_chroma_instance = mocker.Mock()
    mock_chroma_cls = mocker.patch("langchain_chroma.Chroma", return_value=mock_chroma_instance)

    persist_dir = str(tmp_path / "test_chroma_url")
    result = ingest_source(
        source_input="https://example.com/guide",
        is_url=True,
        persist_dir=persist_dir,
        embeddings_instance=DummyMockEmbeddings(),
    )

    assert "Successfully ingested" in result
    assert "https://example.com/guide" in result
    mock_chroma_cls.assert_called_once()
    assert mock_chroma_instance.add_texts.called


def test_ingest_source_empty_input():
    with pytest.raises(ValueError, match="cannot be empty"):
        ingest_source("", is_url=False)


def test_ingest_file_content_valid(tmp_path, mocker):
    mock_chroma_instance = mocker.Mock()
    mock_chroma_cls = mocker.patch("langchain_chroma.Chroma", return_value=mock_chroma_instance)

    content = "This is browsed text content. " * 25
    result = ingest_file_content(
        content=content,
        file_name="browsed_notes.md",
        persist_dir=str(tmp_path / "test_chroma_browse"),
        embeddings_instance=DummyMockEmbeddings(),
    )

    assert "Successfully ingested" in result
    assert "browsed_notes.md" in result
    mock_chroma_cls.assert_called_once()
    assert mock_chroma_instance.add_texts.called
    _, kwargs = mock_chroma_instance.add_texts.call_args
    assert kwargs["metadatas"][0]["source"] == "browsed_notes.md"


def test_ingest_file_content_empty():
    with pytest.raises(ValueError, match="has no text content"):
        ingest_file_content(content="   ", file_name="empty.txt")

