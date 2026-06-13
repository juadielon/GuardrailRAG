# GuardrailRAG

GuardrailRAG is a privacy-first local RAG application that runs entirely on your own machine with Docker. The goal is simple: keep documents, prompts, and model inference local, while still giving you a friendly chat-style interface for asking questions about your own content.

## What this project is for

This project is designed for people who want to:

- ask questions over local files or web content without sending data to a third-party API
- run a small, self-contained RAG stack with Ollama and Streamlit
- keep the model and vector database on the same machine for easier control and privacy
- experiment with a lightweight setup before extending it with advanced guardrails or document pipelines

The main pieces are:

- a local Ollama backend running the Llama model llama3.2:1b
- a Streamlit dashboard for interacting with the RAG flow
- a local vector database folder for embeddings and retrieval

## Local privacy and RAM boundaries

This setup is intentionally built to stay local. No cloud model endpoint is required, and your documents are not sent off-machine as long as you keep the services on your own host.

For a machine with 16 GB total RAM, a practical safety budget is:

- 4 GB reserved for the operating system, browser, and background tools
- 6 GB for the Ollama container and model execution
- 2 GB for Docker overhead and filesystem caches
- 4 GB of headroom for the frontend, local indexing, and general responsiveness

That keeps the total footprint comfortably inside the 16 GB budget. If the system feels slow, reduce the amount of parallel work or close other heavy applications before starting the model.

## Quick start

1. Start the stack:
   docker compose up --build
2. Open the Streamlit interface in your browser at:
   http://localhost:8501
3. Load your documents into the local retrieval flow and ask questions from the dashboard.

The Ollama backend will be available at:

http://localhost:11434

## Saving local storage later

If you want to remove the downloaded model weights later to reclaim disk space, run the following commands from your project folder:

```bash
docker exec -it rag-ollama-backend ollama rm llama3.2:1b
```

If you want to clear the local Ollama cache as well, run:

```bash
docker exec -it rag-ollama-backend sh -lc 'rm -rf /root/.ollama/models || true'
```

This is useful when you are done experimenting and want to free local storage without deleting the rest of your project files.

## Notes

- The model choice is intentionally local and flexible, making it suitable for experimentation and private development.
- The vector database folder is kept out of version control so your local indexes stay on your machine only.
- If you want to make this production-ready later, you can add authentication, logging, document ingestion rules, and stronger retrieval controls.
