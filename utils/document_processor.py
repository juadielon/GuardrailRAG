import ipaddress
import os
import socket
from urllib.parse import urlparse
from typing import List, Optional, Any

import requests
from bs4 import BeautifulSoup


from utils.config import (
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    VECTOR_DB_DIR,
    EMBEDDINGS_MODEL_NAME,
    REQUEST_TIMEOUT,
    BATCH_SIZE,
)


def validate_url(url: str) -> bool:
    """
    Validate that the URL has an http or https scheme and does not target
    private, loopback, multicast, or link-local network addresses (SSRF prevention).
    """
    try:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https"):
            return False

        hostname = parsed.hostname
        if not hostname:
            return False

        # Check if hostname directly represents an IP
        try:
            ip = ipaddress.ip_address(hostname)
            if (
                ip.is_private
                or ip.is_loopback
                or ip.is_link_local
                or ip.is_multicast
                or ip.is_reserved
            ):
                return False
        except ValueError:
            # Hostname is a domain name. If it's "localhost", reject immediately
            if hostname.lower() == "localhost":
                return False
            # Check for local domain names or private domains
            if hostname.lower().endswith((".local", ".internal", ".lan", ".corp")):
                return False
            return True

        return True
    except Exception:
        return False


def validate_local_path(file_path: str, allowed_base: Optional[str] = None) -> str:
    """
    Validate that the local file exists, is a regular file, and stays
    within allowed bounds if an allowed_base directory is supplied.
    """
    if "\x00" in file_path:
        raise ValueError("Invalid null character in file path.")

    resolved_path = os.path.abspath(file_path)

    if allowed_base:
        resolved_base = os.path.abspath(allowed_base)
        if not resolved_path.startswith(resolved_base):
            raise PermissionError(f"Access denied: path {file_path} is outside allowed base directory.")

    if not os.path.exists(resolved_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    if not os.path.isfile(resolved_path):
        raise ValueError(f"Path is not a regular file: {file_path}")

    return resolved_path


def ingest_file_content(
    content: str,
    file_name: str,
    persist_dir: Optional[str] = None,
    embeddings_instance: Optional[Any] = None,
) -> str:
    """
    Ingest text content directly (e.g. from an uploaded file browsed by the user),
    split it into chunks with metadata, and store in the Chroma vector database.
    """
    clean_name = file_name.strip() if file_name else "uploaded_file"
    if not content or not content.strip():
        raise ValueError(f"Uploaded file '{clean_name}' has no text content.")

    target_dir = persist_dir or VECTOR_DB_DIR
    os.makedirs(target_dir, exist_ok=True)

    from langchain_text_splitters import RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_text(content)

    if not chunks:
        raise ValueError(f"Content from '{clean_name}' was too short to produce chunks.")

    from langchain_chroma import Chroma
    if embeddings_instance is not None:
        embeddings = embeddings_instance
    else:
        from langchain_huggingface import HuggingFaceEmbeddings
        embeddings = HuggingFaceEmbeddings(model_name=EMBEDDINGS_MODEL_NAME)

    vector_store = Chroma(
        persist_directory=target_dir,
        embedding_function=embeddings,
    )

    metadatas = [{"source": clean_name, "chunk_index": idx} for idx in range(len(chunks))]

    for start in range(0, len(chunks), BATCH_SIZE):
        batch_chunks = chunks[start : start + BATCH_SIZE]
        batch_metadatas = metadatas[start : start + BATCH_SIZE]
        vector_store.add_texts(texts=batch_chunks, metadatas=batch_metadatas)

    return f"Successfully ingested {len(chunks)} chunks into the local vector database from '{clean_name}'."


def ingest_source(
    source_input: str,
    is_url: bool,
    persist_dir: Optional[str] = None,
    embeddings_instance: Optional[Any] = None,
) -> str:
    """
    Read text from a URL or local file, split it into small chunks with metadata,
    and store the chunks in a local Chroma vector database in batches.
    """
    source_clean = source_input.strip()
    if not source_clean:
        raise ValueError("Source input cannot be empty.")

    target_dir = persist_dir or VECTOR_DB_DIR
    os.makedirs(target_dir, exist_ok=True)

    if is_url:
        if not validate_url(source_clean):
            raise ValueError(
                f"Invalid or prohibited URL: '{source_clean}'. "
                "Only public HTTP/HTTPS URLs are allowed."
            )

        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            )
        }
        try:
            response = requests.get(source_clean, headers=headers, timeout=REQUEST_TIMEOUT)
            response.raise_for_status()
        except requests.RequestException as err:
            raise RuntimeError(f"Failed to fetch content from URL: {err}")

        soup = BeautifulSoup(response.text, "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()

        text = "\n".join(soup.stripped_strings)
        source_name = source_clean
    else:
        valid_path = validate_local_path(source_clean)
        try:
            with open(valid_path, "r", encoding="utf-8") as handle:
                text = handle.read()
        except UnicodeDecodeError:
            raise ValueError(f"Cannot decode file '{source_clean}'. Ensure it is a valid UTF-8 text file.")
        except Exception as err:
            raise RuntimeError(f"Error reading file '{source_clean}': {err}")

        source_name = os.path.basename(valid_path)

    if not text.strip():
        raise ValueError("No text content could be extracted from the specified source.")

    from langchain_text_splitters import RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_text(text)

    if not chunks:
        raise ValueError("Extracted text was too short to produce chunks.")

    from langchain_chroma import Chroma
    if embeddings_instance is not None:
        embeddings = embeddings_instance
    else:
        from langchain_huggingface import HuggingFaceEmbeddings
        embeddings = HuggingFaceEmbeddings(model_name=EMBEDDINGS_MODEL_NAME)

    # Initialize Chroma client
    vector_store = Chroma(
        persist_directory=target_dir,
        embedding_function=embeddings,
    )

    metadatas = [{"source": source_name, "chunk_index": idx} for idx in range(len(chunks))]

    # Insert in configurable batches
    for start in range(0, len(chunks), BATCH_SIZE):
        batch_chunks = chunks[start : start + BATCH_SIZE]
        batch_metadatas = metadatas[start : start + BATCH_SIZE]
        vector_store.add_texts(texts=batch_chunks, metadatas=batch_metadatas)

    return f"Successfully ingested {len(chunks)} chunks into the local vector database from '{source_name}'."
