from typing import Any, Dict, List
import streamlit as st


def init_session_state() -> None:
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "selected_mode" not in st.session_state:
        st.session_state.selected_mode = "general"
    if "tool_usage" not in st.session_state:
        st.session_state.tool_usage = {"general": 0, "web": 0, "rag": 0}
    if "uploaded_documents" not in st.session_state:
        st.session_state.uploaded_documents = []
    if "indexed_chunks" not in st.session_state:
        st.session_state.indexed_chunks = 0
    if "routing_explanation" not in st.session_state:
        st.session_state.routing_explanation = ""


def add_chat_message(role: str, content: str, sources: List[str] = None) -> None:
    if sources is None:
        sources = []
    st.session_state.chat_history.append({
        "role": role,
        "content": content,
        "sources": sources,
    })


def increment_tool_count(route: str) -> None:
    if route not in st.session_state.tool_usage:
        st.session_state.tool_usage[route] = 0
    st.session_state.tool_usage[route] += 1


def set_selected_mode(route: str) -> None:
    st.session_state.selected_mode = route


def add_uploaded_document(filename: str) -> None:
    if filename not in st.session_state.uploaded_documents:
        st.session_state.uploaded_documents.append(filename)
