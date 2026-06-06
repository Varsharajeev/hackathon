"""
PDF ingestion pipeline: file → text → chunks with metadata.
Uses PyPDF for extraction and langchain-text-splitters for chunking.
"""
import hashlib
import os
from typing import Dict, List

from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150


def extract_text_from_pdf(file_path: str) -> str:
    """Extract all text from a PDF, joining pages with double newlines."""
    reader = PdfReader(file_path)
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(p for p in pages if p.strip())


def chunk_text(text: str, filename: str) -> List[Dict]:
    """Split text into overlapping chunks with stable IDs and metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    raw_chunks = splitter.split_text(text)
    chunks: List[Dict] = []
    for i, chunk in enumerate(raw_chunks):
        text_clean = chunk.strip()
        if not text_clean:
            continue
        chunk_id = hashlib.md5(f"{filename}:{i}:{text_clean[:50]}".encode()).hexdigest()
        chunks.append(
            {
                "id": chunk_id,
                "text": text_clean,
                "metadata": {
                    "filename": filename,
                    "chunk_index": i,
                    "total_chunks": len(raw_chunks),
                },
            }
        )
    return chunks


def ingest_pdf(file_path: str, filename: str) -> List[Dict]:
    """Full pipeline: PDF file → list of chunk dicts ready for the vector store."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    text = extract_text_from_pdf(file_path)
    if not text.strip():
        raise ValueError(
            f"No text could be extracted from '{filename}'. "
            "The PDF may be scanned/image-based. Try a text-based PDF."
        )
    return chunk_text(text, filename)
