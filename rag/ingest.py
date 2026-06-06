import os
from pathlib import Path
from typing import List, Dict

from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import BAAIEmbeddings
from langchain.vectorstores import Chroma


def ingest_pdfs(file_paths: List[str], persist_directory: str = "chroma_db") -> Dict[str, int]:
    if not file_paths:
        raise ValueError("No PDF file paths provided for ingestion.")

    documents = []
    for path in file_paths:
        if not Path(path).exists():
            raise FileNotFoundError(f"Uploaded PDF path not found: {path}")
        loader = PyPDFLoader(path)
        page_documents = loader.load()
        for document in page_documents:
            document.metadata["source"] = Path(path).name
        documents.extend(page_documents)

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
    chunks = splitter.split_documents(documents)
    if not chunks:
        raise ValueError("PDF ingestion produced no text chunks.")

    embeddings = BAAIEmbeddings(model_name="bge-small-en-v1.5")
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory,
        collection_name="rag_documents",
    )
    vector_store.persist()

    return {
        "indexed_chunks": len(chunks),
        "persist_directory": persist_directory,
    }
