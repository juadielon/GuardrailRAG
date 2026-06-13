import json
import os

import requests
import streamlit as st

from utils.document_processor import ingest_source

st.set_page_config(page_title="GuardrailRAG Test", layout="centered")
st.title("GuardrailRAG System Check")

with st.sidebar:
    st.header("Ingest Data")
    source_input = st.text_input("Source path or URL", placeholder="Enter a file path or web URL")
    source_type = st.radio("Source type", ["Local File Path", "Web URL"], horizontal=True)
    ingest_button = st.button("Ingest Data")

    if ingest_button:
        if not source_input.strip():
            st.warning("Please enter a file path or URL before ingesting.")
        else:
            try:
                result = ingest_source(source_input.strip(), is_url=(source_type == "Web URL"))
                st.success(result)
            except Exception as exc:
                st.error(f"Ingestion failed: {exc}")

ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

st.subheader("1. Connectivity Check")

try:
    response = requests.get(ollama_url, timeout=5)
    if response.status_code != 200:
        st.error(f"Ollama backend responded, but with status code: {response.status_code}")
        st.stop()

    st.success(f"Successfully connected to Ollama backend at `{ollama_url}`")

    st.subheader("2. Model Initialization Check")

    status_text = st.empty()
    progress_bar = None

    with st.spinner("Streaming gemma4:e4b model status from Ollama..."):
        session = requests.Session()
        pull_response = session.post(
            f"{ollama_url}/api/pull",
            json={"name": "gemma4:e4b", "stream": True},
            stream=True,
            timeout=600,
        )

        if pull_response.status_code != 200:
            st.error(
                f"Failed to initialize model. Backend returned status code: {pull_response.status_code}"
            )
            st.stop()

        for raw_line in pull_response.iter_lines():
            if not raw_line:
                continue

            try:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                payload = json.loads(line)
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue

            status = payload.get("status", "")
            completed = payload.get("completed")
            total = payload.get("total")

            if status == "success" and (total in (None, 0) or completed in (None, 0)):
                status_text.text("Model is already available locally; skipping progress update.")
                st.success("Model `gemma4:e4b` is ready and loaded locally!")
                break

            if total is not None and total > 0:
                if progress_bar is None:
                    progress_bar = st.progress(0.0)

                if completed is not None:
                    percentage = min(1.0, max(0.0, completed / total))
                else:
                    percentage = 0.0

                progress_bar.progress(percentage)
                status_text.text(
                    f"Status: {status} | Completed: {completed} | Total: {total} | "
                    f"Progress: {percentage * 100:.1f}%"
                )
            else:
                status_text.text(f"Status: {status} | Raw state: {payload}")

            if status == "success":
                if progress_bar is not None:
                    progress_bar.progress(1.0)
                st.success("Model `gemma4:e4b` is ready and loaded locally!")
                break

except requests.exceptions.RequestException as e:
    st.error(f"Could not reach Ollama backend. Error details: {e}")