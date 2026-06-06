"""
LangGraph agent pipeline.

Graph structure:
  START → router → {general | web | rag | memory} → END

The router node uses Llama 3 to classify the query, then conditional edges
dispatch to the matching tool node. No simultaneous tool calls.
"""
from typing import Dict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from agent.router import route_query
from agent.state import AgentState
from rag.retriever import retrieve
from tools.web_search import format_search_results, web_search
from utils.llm import get_llm


# ── helpers ──────────────────────────────────────────────────────────────────

def _history_text(history: list, last_n: int = 8) -> str:
    lines = []
    for m in history[-last_n:]:
        role = "User" if m.get("role") == "user" else "Assistant"
        lines.append(f"{role}: {m.get('content', '')[:500]}")
    return "\n".join(lines)


def _error_state(state: AgentState, message: str, tool: str, exc: Exception) -> AgentState:
    return {
        **state,
        "response": message,
        "sources": [],
        "retrieved_docs": [],
        "tool_used": tool,
        "error": str(exc),
    }


# ── node: router ──────────────────────────────────────────────────────────────

def router_node(state: AgentState) -> AgentState:
    return route_query(state)


# ── node: general ─────────────────────────────────────────────────────────────

def general_node(state: AgentState) -> AgentState:
    query = state["query"]
    history_ctx = _history_text(state.get("conversation_history", []))

    system = (
        "You are an expert AI assistant. Answer clearly, thoroughly, and accurately. "
        "Use markdown for code, lists, and structure. "
        "If the question references prior conversation, use that context naturally."
    )
    user_content = (
        f"Conversation so far:\n{history_ctx}\n\nCurrent question: {query}"
        if history_ctx else query
    )

    try:
        llm = get_llm(temperature=0.3)
        resp = llm.invoke([SystemMessage(content=system), HumanMessage(content=user_content)])
        return {
            **state,
            "response": resp.content,
            "sources": [],
            "retrieved_docs": [],
            "tool_used": "Llama 3 (General Knowledge)",
            "error": "",
        }
    except Exception as exc:
        return _error_state(
            state,
            f"⚠️ LLM error: {exc}\n\nPlease check your GROQ_API_KEY and try again.",
            "Llama 3 (General Knowledge)",
            exc,
        )


# ── node: web ─────────────────────────────────────────────────────────────────

def web_node(state: AgentState) -> AgentState:
    query = state["query"]
    history_ctx = _history_text(state.get("conversation_history", []))

    try:
        results = web_search(query, max_results=5)
        context = format_search_results(results)

        system = (
            "You are a research assistant. Using ONLY the web search results below, "
            "answer the user's question comprehensively. "
            "Cite sources inline using [1], [2], etc. "
            "If results are insufficient, say so and share what you know. "
            "Use clear markdown formatting."
        )
        user_content = f"Web search results:\n{context}\n\n"
        if history_ctx:
            user_content += f"Conversation context:\n{history_ctx}\n\n"
        user_content += f"Question: {query}"

        llm = get_llm(temperature=0.2)
        resp = llm.invoke([SystemMessage(content=system), HumanMessage(content=user_content)])

        sources = [
            {"title": r["title"], "url": r["url"], "snippet": r["snippet"]}
            for r in results
            if r.get("url")
        ]
        return {
            **state,
            "response": resp.content,
            "sources": sources,
            "retrieved_docs": [],
            "tool_used": "DuckDuckGo Web Search",
            "error": "",
        }
    except Exception as exc:
        # Graceful fallback to general LLM if web search fails
        fallback = general_node({**state, "route": "GENERAL"})
        return {
            **fallback,
            "tool_used": "Llama 3 — Web search failed, used LLM knowledge",
            "error": str(exc),
        }


# ── node: rag ─────────────────────────────────────────────────────────────────

def rag_node(state: AgentState) -> AgentState:
    query = state["query"]
    history_ctx = _history_text(state.get("conversation_history", []))

    try:
        chunks = retrieve(query, top_k=3)

        if not chunks:
            return {
                **state,
                "response": (
                    "I searched your uploaded documents but couldn't find relevant content. "
                    "Make sure you have uploaded and indexed a PDF, then try rephrasing your question."
                ),
                "sources": [],
                "retrieved_docs": [],
                "tool_used": "TF-IDF + BM25 Retriever",
                "error": "No relevant chunks found in the document store.",
            }

        context = "\n\n".join(
            f"[Chunk {i} — {c['filename']} | {c['similarity']}% match]\n{c['text']}"
            for i, c in enumerate(chunks, 1)
        )

        system = (
            "You are a document analyst. Answer the user's question using ONLY the document "
            "excerpts provided. Quote relevant passages when helpful. "
            "If the documents don't contain enough information, say so clearly. "
            "Use clear markdown formatting."
        )
        user_content = f"Document excerpts:\n{context}\n\n"
        if history_ctx:
            user_content += f"Conversation context:\n{history_ctx}\n\n"
        user_content += f"Question: {query}"

        llm = get_llm(temperature=0.1)
        resp = llm.invoke([SystemMessage(content=system), HumanMessage(content=user_content)])

        sources = [
            {"title": c["filename"], "filename": c["filename"], "similarity": c["similarity"]}
            for c in chunks
        ]
        return {
            **state,
            "response": resp.content,
            "sources": sources,
            "retrieved_docs": chunks,
            "tool_used": "TF-IDF + BM25 Retriever (RAG)",
            "error": "",
        }
    except Exception as exc:
        return _error_state(
            state,
            f"⚠️ Document retrieval failed: {exc}",
            "TF-IDF + BM25 Retriever",
            exc,
        )


# ── node: memory ──────────────────────────────────────────────────────────────

def memory_node(state: AgentState) -> AgentState:
    query = state["query"]
    history = state.get("conversation_history", [])

    # If there's no history to recall, fall back to general
    if not history:
        return general_node({**state, "route": "GENERAL"})

    history_ctx = _history_text(history, last_n=20)

    system = (
        "You are a conversational AI assistant. The user is referring to something "
        "from the current conversation. Use the full conversation history to answer "
        "accurately. Be natural and concise."
    )
    user_content = f"Full conversation:\n{history_ctx}\n\nUser follow-up: {query}"

    try:
        llm = get_llm(temperature=0.3)
        resp = llm.invoke([SystemMessage(content=system), HumanMessage(content=user_content)])
        return {
            **state,
            "response": resp.content,
            "sources": [],
            "retrieved_docs": [],
            "tool_used": "Conversation Memory (SQLite)",
            "error": "",
        }
    except Exception as exc:
        return _error_state(
            state,
            f"⚠️ Memory recall error: {exc}",
            "Conversation Memory (SQLite)",
            exc,
        )


# ── routing function ──────────────────────────────────────────────────────────

def _route_decision(state: AgentState) -> str:
    return {
        "GENERAL": "general",
        "WEB": "web",
        "RAG": "rag",
        "MEMORY": "memory",
    }.get(state.get("route", "GENERAL").upper(), "general")


# ── graph builder ─────────────────────────────────────────────────────────────

def _build_graph():
    g = StateGraph(AgentState)

    g.add_node("router", router_node)
    g.add_node("general", general_node)
    g.add_node("web", web_node)
    g.add_node("rag", rag_node)
    g.add_node("memory", memory_node)

    # Entry point
    g.add_edge(START, "router")

    # Conditional dispatch from router
    g.add_conditional_edges(
        "router",
        _route_decision,
        {"general": "general", "web": "web", "rag": "rag", "memory": "memory"},
    )

    # All tool nodes exit to END
    for node in ("general", "web", "rag", "memory"):
        g.add_edge(node, END)

    return g.compile()


# Compile once at module load — fast because no external connections are made
_graph = _build_graph()


# ── public API ────────────────────────────────────────────────────────────────

def run_agent(
    query: str,
    conversation_history: list,
    has_documents: bool = False,
) -> Dict:
    """Run the agent graph and return the final state dict."""
    initial: AgentState = {
        "query": query,
        "conversation_history": conversation_history,
        "has_documents": has_documents,
        "route": "",
        "response": "",
        "sources": [],
        "confidence": 0.0,
        "reasoning": "",
        "tool_used": "",
        "retrieved_docs": [],
        "error": "",
    }
    try:
        return dict(_graph.invoke(initial))
    except Exception as exc:
        return {
            **initial,
            "route": "ERROR",
            "response": (
                f"⚠️ An unexpected agent error occurred:\n\n```\n{exc}\n```\n\n"
                "Please check your GROQ_API_KEY and try again."
            ),
            "confidence": 0.0,
            "reasoning": "Agent pipeline encountered an unexpected error.",
            "tool_used": "Error Handler",
            "error": str(exc),
        }
