import os
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_community.document_loaders import PyPDFDirectoryLoader, PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_nvidia_ai_endpoints import ChatNVIDIA, NVIDIAEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

DOCS_DIR = Path("./docs")
DEFAULT_CHAT_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"
DEFAULT_EMBED_MODEL = "nvidia/nemotron-3.5-embed-1b"

SUGGESTIONS = {
    ":blue[:material/summarize:] Summarize key topics": "Summarize the main topics covered in the loaded documents.",
    ":green[:material/psychology:] Core concepts": "What are the most important concepts explained in these documents?",
    ":violet[:material/architecture:] Architecture overview": "Explain the core architecture or workflow described in the text.",
}

RAG_PROMPT = ChatPromptTemplate.from_template(
    """Answer the user's question accurately using ONLY the provided context.
If the answer cannot be determined from the context, state clearly that the provided documents do not contain that information.

<context>
{context}
</context>

Question: {input}"""
)

st.set_page_config(
    page_title="NVIDIA NIM Document Q&A",
    page_icon=":material/memory:",
    layout="wide",
)


def resolve_api_key() -> str | None:
    """Resolve NVIDIA API key from environment, Streamlit secrets, or session state."""
    if env_key := os.getenv("NVIDIA_API_KEY"):
        return env_key.strip()
    try:
        if secret_key := st.secrets.get("NVIDIA_API_KEY"):
            return str(secret_key).strip()
    except Exception:
        pass
    if session_key := st.session_state.get("custom_api_key"):
        return str(session_key).strip()
    return None


@st.cache_resource(max_entries=4)
def get_llm(model_name: str, temperature: float, api_key: str) -> ChatNVIDIA:
    return ChatNVIDIA(
        model=model_name,
        temperature=temperature,
        api_key=api_key,
    )


@st.cache_resource(max_entries=2)
def get_embeddings(model_name: str, api_key: str) -> NVIDIAEmbeddings:
    return NVIDIAEmbeddings(
        model=model_name,
        api_key=api_key,
    )


def load_documents_from_sources(
    use_docs_folder: bool,
    uploaded_files: list[Any],
    max_pages: int,
) -> list[Document]:
    documents: list[Document] = []

    if use_docs_folder and DOCS_DIR.exists():
        loader = PyPDFDirectoryLoader(str(DOCS_DIR))
        documents.extend(loader.load())

    if uploaded_files:
        with tempfile.TemporaryDirectory() as tmp_dir:
            for uploaded in uploaded_files:
                temp_path = Path(tmp_dir) / uploaded.name
                temp_path.write_bytes(uploaded.getvalue())
                pdf_docs = PyPDFLoader(str(temp_path)).load()
                for doc in pdf_docs:
                    doc.metadata["source"] = uploaded.name
                documents.extend(pdf_docs)

    if max_pages > 0:
        documents = documents[:max_pages]

    return documents


def build_vector_store(
    api_key: str,
    use_docs_folder: bool,
    uploaded_files: list[Any],
    chunk_size: int,
    chunk_overlap: int,
    max_pages: int,
) -> None:
    if use_docs_folder and not DOCS_DIR.exists() and not uploaded_files:
        st.error(
            "Folder `./docs` does not exist and no PDFs were uploaded. Create `./docs` or upload a PDF file.",
            title="No document source found",
        )
        return

    raw_docs = load_documents_from_sources(use_docs_folder, uploaded_files, max_pages)
    if not raw_docs:
        st.error(
            "No readable text was found. Add text-based PDFs to `./docs` or upload a PDF in the sidebar.",
            title="Empty document set",
        )
        return

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(raw_docs)
    if not chunks:
        st.error(
            "Document splitting produced zero chunks. Check that your PDFs contain selectable text.",
            title="No text chunks created",
        )
        return

    embeddings = get_embeddings(DEFAULT_EMBED_MODEL, api_key)
    st.session_state.vectors = FAISS.from_documents(chunks, embeddings)
    st.session_state.index_stats = {
        "pages": len(raw_docs),
        "chunks": len(chunks),
        "sources": sorted(
            {Path(str(d.metadata.get("source", "Unknown"))).name for d in raw_docs}
        ),
    }


def clear_conversation() -> None:
    st.session_state.messages = []


st.session_state.setdefault("messages", [])
st.session_state.setdefault("index_stats", None)

api_key = resolve_api_key()

with st.sidebar:
    st.header("Configuration")

    if not os.getenv("NVIDIA_API_KEY"):
        st.text_input(
            "NVIDIA API key",
            type="password",
            key="custom_api_key",
            placeholder="nvapi-...",
            help="Create an API key at build.nvidia.com or set NVIDIA_API_KEY in .env.",
        )
        api_key = resolve_api_key()

    st.subheader("Document sources")
    local_pdfs = sorted(DOCS_DIR.glob("*.pdf")) if DOCS_DIR.exists() else []
    use_local = st.toggle(
        f"Include `./docs` folder ({len(local_pdfs)} PDF{'s' if len(local_pdfs) != 1 else ''})",
        value=bool(local_pdfs),
        key="use_local_docs",
    )

    uploaded_pdfs = st.file_uploader(
        "Upload additional PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        key="uploaded_pdfs",
    )

    with st.expander("Chunking & retrieval settings"):
        max_pages = st.slider(
            "Max pages to index",
            min_value=10,
            max_value=300,
            value=50,
            step=10,
            key="max_pages",
            help="Limit indexed pages for faster embedding generation.",
        )
        chunk_size = st.slider(
            "Chunk size (characters)",
            min_value=300,
            max_value=2000,
            value=700,
            step=100,
            key="chunk_size",
        )
        chunk_overlap = st.slider(
            "Chunk overlap (characters)",
            min_value=0,
            max_value=400,
            value=75,
            step=25,
            key="chunk_overlap",
        )
        top_k = st.slider(
            "Retrieved chunks (Top-K)",
            min_value=2,
            max_value=10,
            value=4,
            key="top_k",
        )

    with st.expander("Model settings"):
        model_name = st.text_input(
            "Chat model",
            value=DEFAULT_CHAT_MODEL,
            key="model_name",
        )
        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=1.0,
            value=0.2,
            step=0.1,
            key="temperature",
        )

    build_clicked = st.button(
        "Build vector index",
        icon=":material/database:",
        type="primary",
        width="stretch",
        key="build_index_btn",
        disabled=not api_key,
    )

    if build_clicked and api_key:
        with st.spinner("Embedding documents with NVIDIA NIM..."):
            try:
                build_vector_store(
                    api_key=api_key,
                    use_docs_folder=use_local,
                    uploaded_files=uploaded_pdfs or [],
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    max_pages=max_pages,
                )
            except Exception as exc:
                st.error(f"Failed to build vector store: {exc}", title="Embedding error")

    if stats := st.session_state.get("index_stats"):
        with st.container(border=True):
            st.caption("Active FAISS index")
            col1, col2 = st.columns(2)
            col1.metric("Pages", stats["pages"])
            col2.metric("Chunks", stats["chunks"])
            st.caption("Sources: " + ", ".join(stats["sources"]))

    if st.session_state.messages:
        st.button(
            "Clear chat history",
            icon=":material/delete_sweep:",
            width="stretch",
            on_click=clear_conversation,
            key="clear_chat_btn",
        )

st.title("NVIDIA NIM Document Q&A")
st.caption(
    "Retrieval-augmented generation powered by NVIDIA Nemotron, LangChain, and FAISS"
)

if not api_key:
    st.warning(
        "Set `NVIDIA_API_KEY` in your `.env` file or enter your key in the sidebar to begin.",
        title="API key required",
        icon=":material/key:",
    )

if "vectors" not in st.session_state:
    st.info(
        "Select your PDF sources in the sidebar and click **Build vector index** before asking questions.",
        title="Vector store not initialized",
        icon=":material/info:",
    )

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            if elapsed := msg.get("elapsed"):
                st.caption(f"Response time: {elapsed:.2f}s")
            if sources := msg.get("sources"):
                with st.expander(f"Retrieved context ({len(sources)} chunks)"):
                    for idx, src in enumerate(sources, start=1):
                        page_label = (
                            f" (Page {src['page'] + 1})"
                            if isinstance(src.get("page"), int)
                            else ""
                        )
                        st.markdown(f"**Chunk {idx} — {src['source']}{page_label}**")
                        st.caption(src["content"])
                        if idx < len(sources):
                            st.divider()

user_query = st.chat_input(
    "Ask a question about your documents...",
    disabled=not api_key or "vectors" not in st.session_state,
)

if not st.session_state.messages and api_key and "vectors" in st.session_state:
    suggestion_slot = st.empty()
    picked = suggestion_slot.pills(
        "Suggested questions",
        list(SUGGESTIONS.keys()),
        label_visibility="collapsed",
        key="starter_suggestions",
    )
    if picked:
        user_query = SUGGESTIONS[picked]
    if user_query:
        suggestion_slot.empty()

if user_query:
    st.session_state.messages.append(
        {"id": uuid.uuid4().hex, "role": "user", "content": user_query}
    )
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        try:
            os.environ["NVIDIA_API_KEY"] = api_key or ""
            llm = get_llm(model_name, temperature, api_key or "")
            document_chain = create_stuff_documents_chain(llm, RAG_PROMPT)
            retriever = st.session_state.vectors.as_retriever(
                search_kwargs={"k": top_k}
            )
            retrieval_chain = create_retrieval_chain(retriever, document_chain)

            start_time = time.perf_counter()
            with st.spinner("Searching context and generating answer..."):
                response = retrieval_chain.invoke({"input": user_query})
            elapsed = time.perf_counter() - start_time

            answer = response.get("answer", "No response returned.")
            context_docs: list[Document] = response.get("context", [])
            serialized_sources = [
                {
                    "source": Path(str(doc.metadata.get("source", "Document"))).name,
                    "page": doc.metadata.get("page"),
                    "content": doc.page_content,
                }
                for doc in context_docs
            ]

            st.markdown(answer)
            st.caption(f"Response time: {elapsed:.2f}s")

            if serialized_sources:
                with st.expander(
                    f"Retrieved context ({len(serialized_sources)} chunks)"
                ):
                    for idx, src in enumerate(serialized_sources, start=1):
                        page_label = (
                            f" (Page {src['page'] + 1})"
                            if isinstance(src.get("page"), int)
                            else ""
                        )
                        st.markdown(f"**Chunk {idx} — {src['source']}{page_label}**")
                        st.caption(src["content"])
                        if idx < len(serialized_sources):
                            st.divider()

            st.session_state.messages.append(
                {
                    "id": uuid.uuid4().hex,
                    "role": "assistant",
                    "content": answer,
                    "elapsed": elapsed,
                    "sources": serialized_sources,
                }
            )
        except Exception as exc:
            st.error(f"Query failed: {exc}", title="Generation error")
