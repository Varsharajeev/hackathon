import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

from langchain.embeddings import BAAIEmbeddings
from langchain.vectorstores import Chroma

from utils.llm import GroqClient


def _load_vector_store(persist_directory: str) -> Chroma:
    if not Path(persist_directory).exists():
        raise FileNotFoundError("Chroma vector store directory does not exist. Upload PDFs and index them first.")

    embeddings = BAAIEmbeddings(model_name="bge-small-en-v1.5")
    return Chroma(persist_directory=persist_directory, embedding_function=embeddings)


def _score_to_confidence(score: float) -> float:
    if score <= 0:
        return 0.0
    return round(min(1.0, 1.0 / (score + 0.1)), 2)


def retrieve_rag(query: str, persist_directory: str = "chroma_db", client: GroqClient = None, top_k: int = 3) -> Dict[str, Any]:
    vector_store = _load_vector_store(persist_directory)
    try:
        search_results = vector_store.similarity_search_with_score(query, k=top_k)
    except AttributeError:
        docs = vector_store.similarity_search(query, k=top_k)
        search_results = [(doc, 0.0) for doc in docs]

    if not search_results:
        raise ValueError("RAG retrieval returned no results. Please verify the indexed documents.")

    context_blocks = []
    sources = []
    scores: List[float] = []
    for index, (document, score) in enumerate(search_results):
        source = document.metadata.get("source", f"chunk-{index + 1}")
        snippet = document.page_content.strip().replace("\n", " ")
        context_blocks.append(f"Source: {source}\n{snippet}")
        sources.append(source)
        scores.append(float(score))

    context = "\n\n".join(context_blocks)
    confidence = _score_to_confidence(scores[0]) if scores else 0.0

    if client is None:
        client = GroqClient()

    answer_prompt = (
        "You are a RAG assistant. Use the retrieved document excerpts to answer the user query precisely. "
        "If the answer is not contained in the documents, say you could not find a reliable answer from the uploaded content.\n\n"
        f"Retrieved content:\n{context}\n\n"
        f"User question: {query}\n\n"
        "Answer in a concise, helpful way and include citations to the sources."
    )

    answer_text = client.generate_text(answer_prompt, max_tokens=450, temperature=0.2)
    return {
        "answer": answer_text,
        "sources": list(dict.fromkeys(sources)),
        "confidence": confidence,
    }
