# RAG AWS Bedrock

Retrieval-Augmented Generation (RAG) demo that lets you chat with your own PDF corpus using Amazon Bedrock foundation models. The Streamlit UI handles PDF ingestion, chunking, Titan-text embeddings, FAISS vector search, and dynamic LLM selection (Claude, Llama 2 chat, or AI21). A local fallback app is included for quick offline experimentation with Hugging Face models.

## Features
- Ingest PDFs from `data/` and split them with LangChain's recursive text splitter.
- Build or reload a FAISS vector index backed by Amazon Titan `embed-text-v1` embeddings.
- Ask grounded questions through an intuitive Streamlit interface.
- Toggle between Bedrock-hosted models (Claude, Llama2 chat, AI21) without changing code.
- Cache heavy Bedrock clients, embeddings, and vector stores for fast reloads.
- Run `app_local.py` to try the same workflow entirely on your machine (MiniLM embeddings + DistilGPT2).

## Prerequisites
- Python 3.12 or newer.
- AWS account with access to Amazon Bedrock models you plan to call.
- Configured AWS credentials (env vars or CLI profile) with the necessary Bedrock permissions.
- PDFs placed in `data/` (subdirectories are fine).

## Setup
Using **uv** (preferred):
```bash
uv sync
```

Using **pip**:
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Configure AWS Access
Make sure the runtime can reach Bedrock. Any standard AWS authentication mechanism works:
- Environment variables: `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, and `AWS_REGION`.
- Shared credentials/config files (`~/.aws/credentials`, `~/.aws/config`) with a default or named profile.
- AWS SSO profiles.

Set `AWS_REGION` to a region that supports the Bedrock models you intend to use (for example `us-east-1`).

## Prepare and Index Documents
1. Drop the PDFs you want to chat with into `data/`.
2. Launch the Streamlit app (commands below).
3. In the sidebar, click **Build / Update Vectors**. This loads PDFs, chunks text, embeds with Titan, and writes a FAISS index to `faiss_index/`.

The cached index is reused across restarts until you rebuild it.

## Run the Bedrock App
```bash
uv run streamlit run app.py
```
- Type a question about your documents.
- Click **Claude Output** or **Llama2 Output** to pick the answering model (Claude internally mapped to `ai21` in the sample code; adjust in `get_llm`).
- Responses combine retrieved context and the chosen LLM.

## Run the Local Offline Mode
If you just want to validate the flow without AWS:
```bash
uv run streamlit run app_local.py
```
This mode swaps in Hugging Face MiniLM embeddings, a FAISS index, and DistilGPT2 for responses. It uses the same `data/` folder and persists vectors to `faiss_index/`.

## Project Layout
```
RAG AWS Bedrock/
├─ app.py                # Streamlit app backed by Amazon Bedrock
├─ app_local.py          # Streamlit app that runs fully local
├─ data/                 # Place source PDFs here
├─ faiss_index/          # Persisted FAISS vector store
├─ requirements.txt      # Minimal dependency set for pip
├─ pyproject.toml        # Project metadata + uv/PEP 621 dependencies
└─ uv.lock               # Locked dependency graph for uv
```

## Customization Tips
- **Chunking**: tweak `chunk_size` and `chunk_overlap` in `app.py` / `app_local.py` to match your PDF structure.
- **Models**: update `model_map` in `get_llm` to add additional Bedrock models or alter sampling parameters.
- **Prompting**: adjust the `PROMPT` template to change answer length, tone, or citations.
- **Vector store location**: change the `persist_dir` argument if you prefer a different path.

## Troubleshooting
- **Vector store missing**: run the sidebar "Build / Update Vectors" button; it must exist before querying.
- **AccessDeniedException**: verify the IAM policy attached to your AWS credentials allows `bedrock:InvokeModel` and `bedrock:InvokeModelWithResponseStream`.
- **Slow responses**: reduce `max_tokens` in `get_llm`, trim chunk sizes, or use smaller models (e.g., `anthropic.claude-instant-v1`).
- **Local mode crashes**: ensure you have enough RAM/VRAM; lower `max_new_tokens` or switch to an even smaller Hugging Face model.

