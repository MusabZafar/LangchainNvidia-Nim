import streamlit as st
import os
import time
from dotenv import load_dotenv
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings, ChatNVIDIA
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_classic.chains import create_retrieval_chain
from langchain_community.vectorstores import FAISS

load_dotenv()

# Load the Nvidia API Key
api_key = os.getenv("NVIDIA_API_KEY")
if not api_key:
    st.error("NVIDIA_API_KEY not found in .env file.")
    st.stop()
os.environ["NVIDIA_API_KEY"] = api_key

llm = ChatNVIDIA(model="nvidia/nemotron-3.5-lightning-30b-a3b")


def vector_embedding():
    if "vectors" not in st.session_state:
        if not os.path.exists("./docs"):
            st.error("Folder './docs' does not exist. Create it and add at least one PDF file.")
            return
        st.session_state.embeddings = NVIDIAEmbeddings(model="nvidia/nemotron-3.5-embed-1b")
        st.session_state.loader = PyPDFDirectoryLoader("./docs")
        st.session_state.docs = st.session_state.loader.load()
        if not st.session_state.docs:
            st.error("No readable PDF text found in './docs'. Add at least one text-based PDF file.")
            return
        st.session_state.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=700, chunk_overlap=50
        )
        st.session_state.final_documents = st.session_state.text_splitter.split_documents(
            st.session_state.docs[:30]
        )
        st.session_state.vectors = FAISS.from_documents(
            st.session_state.final_documents, st.session_state.embeddings
        )
        st.success("Vector Store DB FAISS is ready using NvidiaEmbeddings")


st.title("Nvidia NIM Document Q&A")

prompt = ChatPromptTemplate.from_template(
    """
    Answer the questions based on the provided context only.
    Please provide the most accurate response based on the question.
    <context>
    {context}
    </context>
    Questions: {input}
    """
)

prompt1 = st.text_input("Enter Your Question From Documents")

if st.button("Documents Embedding"):
    with st.spinner("Embedding documents..."):
        vector_embedding()

if prompt1:
    if "vectors" not in st.session_state:
        st.warning("Please click 'Documents Embedding' first to load the documents.")
    else:
        document_chain = create_stuff_documents_chain(llm, prompt)
        retriever = st.session_state.vectors.as_retriever()
        retrieval_chain = create_retrieval_chain(retriever, document_chain)

        start = time.process_time()
        response = retrieval_chain.invoke({"input": prompt1})
        st.write(f"Response time: {time.process_time() - start:.2f}s")
        st.write(response["answer"])

        with st.expander("Document Similarity Search"):
            for i, doc in enumerate(response["context"]):
                st.write(doc.page_content)
                st.write("--------------------------------")
