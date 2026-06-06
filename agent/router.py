import json
import re
from typing import Dict

from utils.llm import GroqClient


def classify_route(query: str, has_rag: bool = False) -> str:
    client = GroqClient()
    prompt = (
        "You are a router that selects the best processing mode for a user query. "
        "Possible routes are: general, web, rag. "
        "Return only a single JSON object with one field named 'route'. "
        "If the query requires current web information, return 'web'. "
        "If the query asks about uploaded documents or internal company policy and RAG is available, return 'rag'. "
        "If the query is a general question or coding request, return 'general'. "
        "Do not include any explanation outside the JSON object. "
        f"Has RAG data available: {has_rag}.\n"
        f"User query: {query}\n"
        "Examples:\n"
        "Explain Artificial Intelligence. -> {\"route\": \"general\"}\n"
        "Latest AI news -> {\"route\": \"web\"}\n"
        "What is the company leave policy? -> {\"route\": \"rag\"}\n"
    )
    response = client.generate_text(prompt, max_tokens=150, temperature=0.0)
    route = _extract_route(response)

    if route == "rag" and not has_rag:
        return "general"
    return route


def _extract_route(response_text: str) -> str:
    try:
        json_text = re.search(r"\{.*\}", response_text, re.DOTALL)
        if json_text:
            payload = json.loads(json_text.group())
            route = payload.get("route", "general").strip().lower()
            if route in {"general", "web", "rag"}:
                return route
    except json.JSONDecodeError:
        pass

    normalized = response_text.strip().lower()
    if "web" in normalized or "latest" in normalized or "news" in normalized:
        return "web"
    if "rag" in normalized or "document" in normalized or "policy" in normalized:
        return "rag"
    return "general"
