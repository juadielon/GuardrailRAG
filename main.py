import json
import os

import requests
import streamlit as st
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama

from utils.config import (
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    VECTOR_DB_DIR,
    EMBEDDINGS_MODEL_NAME,
    RETRIEVAL_K,
    MAX_HISTORY_TURNS,
    LLM_NUM_CTX,
    LLM_TEMPERATURE,
)
from utils.document_processor import ingest_source, ingest_file_content
from utils.guardrails import validate_user_input, detect_prompt_injection, check_grounding
from utils.memory_manager import (
    get_conversation_history_window,
    format_conversation_history,
    build_rag_prompt,
)
from utils.web_search import generate_search_query

st.set_page_config(page_title="GuardrailRAG", layout="wide")
st.title("GuardrailRAG")
st.caption("A privacy-first local RAG assistant with Ollama, Chroma, session memory, and guardrails.")

@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBEDDINGS_MODEL_NAME)

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Ingest Data")
    source_type = st.radio(
        "Source type",
        ["Browse File", "Web URL"],
        horizontal=True,
    )

    if source_type == "Browse File":
        uploaded_file = st.file_uploader(
            "Choose a file to ingest",
            type=["txt", "md", "csv", "json", "py", "html", "log"],
            help="Browse and select any document to index into the private vector database.",
        )
        if st.button("Ingest Uploaded File"):
            if uploaded_file is None:
                st.warning("Please browse and select a file before ingesting.")
            else:
                try:
                    content_str = uploaded_file.read().decode("utf-8", errors="replace")
                    result = ingest_file_content(
                        content=content_str,
                        file_name=uploaded_file.name,
                        persist_dir=VECTOR_DB_DIR,
                        embeddings_instance=load_embeddings(),
                    )
                    st.success(result)
                except Exception as exc:
                    st.error(f"Ingestion failed: {exc}")

    else:  # Web URL
        url_input = st.text_input("Web URL", placeholder="https://example.com/docs")
        if st.button("Ingest Web URL"):
            if not url_input.strip():
                st.warning("Please enter a web URL before ingesting.")
            else:
                try:
                    result = ingest_source(
                        url_input.strip(),
                        is_url=True,
                        persist_dir=VECTOR_DB_DIR,
                        embeddings_instance=load_embeddings(),
                    )
                    st.success(result)
                except Exception as exc:
                    st.error(f"Ingestion failed: {exc}")

    st.divider()
    st.header("Session Memory")
    st.caption(f"Remembering up to last {MAX_HISTORY_TURNS} message turns.")
    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.header("Privacy Controls")
    enable_internet_research = st.checkbox(
        "Enable Internet Research Assistance",
        value=False,
        help="When enabled, the app can propose an online search query for follow-up research.",
    )

with st.expander("🖥️ System Diagnostics & Model Status", expanded=False):
    st.subheader("Connectivity Check")

    try:
        response = requests.get(OLLAMA_BASE_URL, timeout=5)
        if response.status_code != 200:
            st.error(f"Ollama backend responded, but with status code: {response.status_code}")
        else:
            st.success(f"Successfully connected to Ollama backend at `{OLLAMA_BASE_URL}`")

            st.subheader("Model Initialization Check")
            status_text = st.empty()
            progress_bar = None

            with st.spinner(f"Streaming {OLLAMA_MODEL} model status from Ollama..."):
                session = requests.Session()
                pull_response = session.post(
                    f"{OLLAMA_BASE_URL}/api/pull",
                    json={"name": OLLAMA_MODEL, "stream": True},
                    stream=True,
                    timeout=300,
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
                            st.success(f"Model `{OLLAMA_MODEL}` is ready and loaded locally!")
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
                            st.success(f"Model `{OLLAMA_MODEL}` is ready and loaded locally!")
                            break
    except requests.exceptions.RequestException as e:
        st.error(f"Could not reach Ollama backend. Error details: {e}")

st.subheader("Chat with your local knowledge base")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

query = st.chat_input("Ask a question about your sources...")

if query:
    # 1. Guardrail Input Validation
    is_valid, validation_err = validate_user_input(query)
    if not is_valid:
        st.warning(f"Guardrail Alert: {validation_err}")
    else:
        # 2. Guardrail Prompt Injection Detection
        is_injection, injection_reason = detect_prompt_injection(query)
        if is_injection:
            st.error(f"Security Alert: {injection_reason}")
            st.session_state.messages.append({"role": "user", "content": query})
            with st.chat_message("user"):
                st.markdown(query)
            with st.chat_message("assistant"):
                refusal_msg = (
                    "I cannot process this query as it triggered a prompt safety guardrail. "
                    "Please rephrase your question."
                )
                st.markdown(refusal_msg)
            st.session_state.messages.append({"role": "assistant", "content": refusal_msg})
        else:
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

            # 3. Vector DB Retrieval
            embeddings = load_embeddings()
            try:
                vector_store = Chroma(
                    persist_directory=VECTOR_DB_DIR,
                    embedding_function=embeddings,
                )
                retrieved_docs = vector_store.similarity_search(query, k=RETRIEVAL_K)
            except Exception as exc:
                retrieved_docs = []
                st.warning(f"No local vector index is available yet: {exc}")

            context_chunks = [doc.page_content for doc in retrieved_docs if getattr(doc, "page_content", "")]
            context_text = "\n\n".join(context_chunks) if context_chunks else "No local chunks were found in the vector database."

            # 4. In-Session Conversational Memory Integration
            # Exclude the current query (which was just appended) to obtain past dialogue history
            past_messages = get_conversation_history_window(
                st.session_state.messages,
                max_turns=MAX_HISTORY_TURNS,
                exclude_last=True,
            )
            formatted_history = format_conversation_history(past_messages)

            # Grounding check for user guidance
            is_grounded, grounding_msg = check_grounding(context_text, has_history=bool(past_messages))
            if not is_grounded:
                st.caption(f"ℹ️ {grounding_msg}")

            # 5. Build Unified RAG Prompt
            prompt = build_rag_prompt(
                context_text=context_text,
                query=query,
                conversation_history=formatted_history,
            )

            if not enable_internet_research:
                try:
                    llm = ChatOllama(
                        model=OLLAMA_MODEL,
                        base_url=OLLAMA_BASE_URL,
                        temperature=LLM_TEMPERATURE,
                        num_ctx=LLM_NUM_CTX,
                        streaming=True,
                    )

                    with st.chat_message("assistant"):
                        final_reply = st.write_stream(llm.stream(prompt))

                    final_reply = final_reply or "I could not generate a response from the local model."
                    st.session_state.messages.append({"role": "assistant", "content": final_reply})
                except Exception as exc:
                    st.error(f"Local generation failed: {exc}")
