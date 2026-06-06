from typing import List, Dict, Any
from duckduckgo_search import ddg

from utils.llm import GroqClient


def search_duckduckgo(query: str, client: GroqClient = None, max_results: int = 5) -> Dict[str, Any]:
    if client is None:
        client = GroqClient()

    results = ddg(query, max_results=max_results)
    if not results:
        raise ValueError("DuckDuckGo search returned no results. Try a different query.")

    top_snippets = []
    sources: List[str] = []
    for item in results[:max_results]:
        title = item.get("title", "Untitled")
        href = item.get("href") or item.get("link") or "Unknown URL"
        body = item.get("body", "")
        snippet = f"{title}: {body} ({href})"
        top_snippets.append(snippet)
        sources.append(href)

    summary_prompt = (
        "You are a web intelligence assistant. Summarize the following top web search results into a short and actionable answer. "
        "Include the most relevant insights and list the URLs at the end.\n\n"
        f"Search query: {query}\n\n"
        "Search results:\n"
        + "\n".join(top_snippets)
    )

    summary = client.generate_text(summary_prompt, max_tokens=400, temperature=0.2)
    return {
        "summary": summary,
        "sources": list(dict.fromkeys(sources)),
    }
