import os
from pathlib import Path

# Base Paths
DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parent.parent
# In Docker, project files are at /app. Fall back to local path if running outside.
DEFAULT_VECTOR_DB_DIR = (
    "/app/data/vector_db"
    if os.path.exists("/app") or os.getenv("RUNNING_IN_DOCKER") == "true"
    else str(DEFAULT_PROJECT_ROOT / "data" / "vector_db")
)

# Ollama Backend Settings
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:1b")
OLLAMA_REQUEST_TIMEOUT = int(os.getenv("OLLAMA_REQUEST_TIMEOUT", "120"))

# Vector Database and Retrieval Settings
VECTOR_DB_DIR = os.getenv("VECTOR_DB_DIR", DEFAULT_VECTOR_DB_DIR)
EMBEDDINGS_MODEL_NAME = os.getenv("EMBEDDINGS_MODEL_NAME", "all-MiniLM-L6-v2")
RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", "3"))

# Conversational Memory Settings
MAX_HISTORY_TURNS = int(os.getenv("MAX_HISTORY_TURNS", "6"))  # Keep up to last N messages (user+assistant pairs)
LLM_NUM_CTX = int(os.getenv("LLM_NUM_CTX", "2048"))
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))

# Document Ingestion Settings
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))
REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "30"))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "10"))
