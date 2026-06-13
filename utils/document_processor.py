import os
import time

import requests
from bs4 import BeautifulSoup
from langchain_chroma import Chroma
from langchain_community.document_loaders import TextLoader
from langchain_community.embeddings import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


def ingest_source(source_input: str, is_url: bool) -> str:
    """
    Read text from a URL or local file, split it into small chunks,
    and store the chunks in a local Chroma vector database.
    """
    if is_url:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        }
        response = requests.get(source_input, headers=headers, timeout=30)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")

        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()

        text = "\n".join(soup.stripped_strings)
    else:
        with open(source_input, "r", encoding="utf-8") as handle:
            text = handle.read()

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_text(text)

    persist_dir = os.path.join("/app", "data", "vector_db")
    os.makedirs(persist_dir, exist_ok=True)

    embeddings = OllamaEmbeddings(
        base_url="http://rag-ollama-backend:11434",
        model="gemma4:e4b",
    )

    if chunks:
        vector_store = Chroma.from_texts(
            texts=[chunks[0]],
            embedding=embeddings,
            persist_directory=persist_dir,
        )

        for start in range(1, len(chunks), 10):
            batch = chunks[start:start + 10]
            vector_store.add_texts(batch)
            time.sleep(0.1)
    else:
        vector_store = Chroma(
            embedding_function=embeddings,
            persist_directory=persist_dir,
        )

    vector_store.persist()

    return f"Successfully ingested {len(chunks)} chunks into the local vector database."
