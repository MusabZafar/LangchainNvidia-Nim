# NVIDIA NIM Document Q&A (RAG)

A small project that uses NVIDIA NIM models through two entry points:

| File | Purpose |
|------|---------|
| `apps.py` | Streamlit app that answers questions about PDF documents (RAG with LangChain + FAISS) |
| `app.py` | Command-line script that streams a chat completion from NVIDIA NIM |

![python](https://img.shields.io/badge/python-3776AB?style=flat-square&logo=python&logoColor=white)
![nvidia](https://img.shields.io/badge/nvidia--nim-76B900?style=flat-square&logo=nvidia&logoColor=white)
![nemotron](https://img.shields.io/badge/nemotron-76B900?style=flat-square)
![langchain](https://img.shields.io/badge/langchain-1C3C3C?style=flat-square)
![rag](https://img.shields.io/badge/rag-0969DA?style=flat-square)
![faiss](https://img.shields.io/badge/faiss-0969DA?style=flat-square)
![streamlit](https://img.shields.io/badge/streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![generative-ai](https://img.shields.io/badge/generative--ai-0969DA?style=flat-square)

## Tech stack

- **Python**: core language
- **NVIDIA NIM / Nemotron**: chat and embedding models
- **LangChain**: retrieval and prompt chains
- **FAISS**: vector similarity search
- **Streamlit**: web UI
- **PyPDF**: PDF text extraction
- **OpenAI SDK**: OpenAI-compatible client for the CLI script
- **python-dotenv**: loads the API key from `.env`

## How it works

1. PDFs from `./docs` (and optional uploads) are loaded and split into chunks.
2. Chunks are embedded with `nvidia/nemotron-3.5-embed-1b` and stored in a FAISS index.
3. For each question, the top matching chunks are retrieved.
4. `nvidia/nemotron-3.5-lightning-30b-a3b` answers using only that context.

## Requirements

- Python 3.10+
- An NVIDIA API key from [build.nvidia.com](https://build.nvidia.com)

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create a `.env` file in the project root (it is git-ignored):

```
NVIDIA_API_KEY=nvapi-your-key-here
```

## Usage

### Streamlit document Q&A

1. Put one or more text-based PDFs in `docs/`.
2. Start the app:
   ```powershell
   streamlit run apps.py
   ```
3. Build the vector index, then ask questions.

### CLI streaming demo

```powershell
python app.py "Explain gradient descent briefly"
```

## Project structure

```
.
├── app.py             # CLI streaming demo
├── apps.py            # Streamlit RAG app
├── docs/              # PDFs to index
├── requirements.txt
└── .env               # API key (not committed)
```

## Notes

- Never commit `.env` or your API key.
- Scanned (image-only) PDFs have no extractable text and won't work.
- Embedding many pages makes API calls; large PDFs take longer.
