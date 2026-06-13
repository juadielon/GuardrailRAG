import json
import os

import requests
import streamlit as st
from langchain_chroma import Chroma
from langchain_community.embeddings import OllamaEmbeddings

from utils.document_processor import ingest_source
from utils.web_search import generate_search_query

st.set_page_config(page_title="GuardrailRAG", layout="wide")
st.title("GuardrailRAG")
st.caption("A privacy-first local RAG assistant with Ollama, Chroma, and optional online research support.")

if "messages" not in st.session_state:
    st.session_state.messages = []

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

with st.sidebar:
    st.header("Privacy Controls")
    enable_internet_research = st.checkbox(
        "Enable Internet Research Assistance",
        value=False,
        help="When enabled, the app can propose an online search query for follow-up research.",
    )

with st.expander("🖥️ System Diagnostics & Model Status", expanded=False):
    st.subheader("Connectivity Check")

    try:
        response = requests.get(ollama_url, timeout=5)
        if response.status_code != 200:
            st.error(f"Ollama backend responded, but with status code: {response.status_code}")
        else:
            st.success(f"Successfully connected to Ollama backend at `{ollama_url}`")

            st.subheader("Model Initialization Check")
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
                else:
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

st.subheader("Chat with your local knowledge base")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

query = st.chat_input("Ask a question about your sources...")

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    if enable_internet_research:
        search_query = generate_search_query(query)
        st.warning("Internet Research Assistance is enabled. The local answer path is paused for confirmation.")
        st.info(f"Proposed search query: {search_query}")

        approve_col, cancel_col = st.columns(2)
        with approve_col:
            if st.button("Approve and Search Online", key="approve_search"):
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": (
                            "Approved for online research. The generated search query is: "
                            f"{search_query}. This local demo will now continue with the approved query."
                        ),
                    }
                )
                st.rerun()
        with cancel_col:
            if st.button("Cancel and Stay Local", key="cancel_search"):
                st.info("Continuing with the local-only response path.")

    embeddings = OllamaEmbeddings(
        base_url="http://rag-ollama-backend:11434",
        model="gemma4:e4b",
    )

    try:
        vector_store = Chroma(
            persist_directory="/app/data/vector_db",
            embedding_function=embeddings,
        )
        retrieved_docs = vector_store.similarity_search(query, k=3)
    except Exception as exc:
        retrieved_docs = []
        st.warning(f"No local vector index is available yet: {exc}")

    context_chunks = [doc.page_content for doc in retrieved_docs if getattr(doc, "page_content", "")]
    context_text = "\n\n".join(context_chunks) if context_chunks else "No local chunks were found in the vector database."

    prompt = (
        "You are a helpful local assistant. Use the retrieved context below to answer the user's question. "
        "If there is no relevant local context, say so clearly. When the answer involves an architecture or "
        "systems diagram, format it using a valid Markdown Mermaid code fence.\n\n"
        "Context fragments:\n"
        f"{context_text}\n\n"
        "User question:\n"
        f"{query}"
    )

    if not enable_internet_research:
        try:
            with st.chat_message("assistant"):
                response_placeholder = st.empty()
                stream_response = requests.post(
                    f"{ollama_url}/api/generate",
                    json={
                        "model": "gemma4:e4b",
                        "prompt": prompt,
                        "stream": True,
                        "options": {"num_ctx": 2048},
                    },
                    stream=True,
                    timeout=180,
                )

                if stream_response.status_code != 200:
                    raise requests.HTTPError(f"Ollama returned status {stream_response.status_code}")

                full_reply = []
                for raw_line in stream_response.iter_lines():
                    if not raw_line:
                        continue
                    try:
                        payload = json.loads(raw_line.decode("utf-8", errors="ignore"))
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        continue

                    token = payload.get("response", "")
                    if token:
                        full_reply.append(token)
                        response_placeholder.markdown("".join(full_reply))

                final_reply = "".join(full_reply).strip() or "I could not generate a response from the local model."
                response_placeholder.markdown(final_reply)

            st.session_state.messages.append({"role": "assistant", "content": final_reply})
        except requests.exceptions.RequestException as exc:
            st.error(f"Local generation failed: {exc}")
