import os
import pytest
from utils import config


def test_default_config_values():
    assert config.OLLAMA_MODEL == "llama3.2:1b"
    assert config.EMBEDDINGS_MODEL_NAME == "all-MiniLM-L6-v2"
    assert config.RETRIEVAL_K == 3
    assert config.MAX_HISTORY_TURNS == 6
    assert config.CHUNK_SIZE == 500
    assert config.CHUNK_OVERLAP == 50
    assert config.BATCH_SIZE == 10
    assert config.REQUEST_TIMEOUT == 30
    assert config.VECTOR_DB_DIR is not None


def test_custom_environment_override(monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "custom-model:latest")
    monkeypatch.setenv("MAX_HISTORY_TURNS", "10")
    monkeypatch.setenv("RETRIEVAL_K", "5")

    import importlib
    importlib.reload(config)

    assert config.OLLAMA_MODEL == "custom-model:latest"
    assert config.MAX_HISTORY_TURNS == 10
    assert config.RETRIEVAL_K == 5

    # Reset
    monkeypatch.undo()
    importlib.reload(config)
