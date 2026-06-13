import streamlit as st
import requests
import os

st.set_page_config(page_title="GuardrailRAG Test", layout="centered")
st.title("GuardrailRAG System Check")

# Get the backend URL from the Docker environment variable
ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

st.subheader("1. Connectivity Check")
try:
    # Test if the Python app can reach the Ollama container
    response = requests.get(ollama_url, timeout=5)
    if response.status_code == 200:
        st.success(f"Successfully connected to Ollama backend at `{ollama_url}`")
        
        st.subheader("2. Model Initialization Check")
        # Try to pull gemma4:e4b programmatically so you don't need the terminal
        with st.spinner("Checking for gemma4:e4b model status (Downloading if missing)..."):
            pull_response = requests.post(
                f"{ollama_url}/api/pull", 
                json={"name": "gemma4:e4b", "stream": False},
                timeout=300
            )
            if pull_response.status_code == 200:
                st.success("Model `gemma4:e4b` is ready and loaded locally!")
            else:
                st.error(f"Failed to initialize model. Backend returned status code: {pull_response.status_code}")
    else:
        st.error(f"Ollama backend responded, but with status code: {response.status_code}")
except requests.exceptions.RequestException as e:
    st.error(f"Could not reach Ollama backend. Error details: {e}")