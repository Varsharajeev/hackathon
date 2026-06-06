import os
import re
import json
from typing import Optional, Dict, Any

from dotenv import load_dotenv
import requests

load_dotenv()

GROQ_API_URL = "https://api.groq.com/v1/completions"
DEFAULT_GROQ_MODEL = "groq-wizard-1.0"


class GroqClient:
    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None) -> None:
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        self.model = model or os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)
        if not self.api_key:
            raise EnvironmentError("GROQ_API_KEY is missing. Please set it in your environment or .env file.")

    def generate_text(
        self,
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.2,
    ) -> str:
        payload = {
            "model": self.model,
            "input": prompt,
            "max_output_tokens": max_tokens,
            "temperature": temperature,
        }
        response = requests.post(
            GROQ_API_URL,
            json=payload,
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=45,
        )
        if response.status_code != 200:
            raise ConnectionError(
                f"Groq API request failed with status {response.status_code}: {response.text}"
            )

        body = response.json()
        return self._parse_output(body)

    def _parse_output(self, response_body: Dict[str, Any]) -> str:
        if isinstance(response_body, dict):
            if "output" in response_body and response_body["output"]:
                first = response_body["output"][0]
                if isinstance(first, dict):
                    content = first.get("content", [])
                    if isinstance(content, list):
                        texts = [item.get("text", "") for item in content if item.get("type") == "output_text"]
                        if texts:
                            return "".join(texts).strip()
            if "results" in response_body:
                results = response_body["results"]
                if isinstance(results, list) and results:
                    first = results[0]
                    if isinstance(first, dict) and "output_text" in first:
                        return first["output_text"].strip()
        raw = json.dumps(response_body)
        match = re.search(r"\{.*\}", raw)
        return match.group(0) if match else str(response_body)

    def classify_route(self, query: str, has_rag: bool = False) -> Dict[str, str]:
        classification_prompt = (
            "Classify the following user request into one of: general, web, rag. "
            "Respond only with valid JSON that contains a single field named 'route'.\n"
            f"Has RAG data available: {has_rag}.\n"
            f"User request: {query}\n"
        )
        text = self.generate_text(classification_prompt, max_tokens=120, temperature=0.0)
        try:
            json_text = re.search(r"\{.*\}", text, re.DOTALL)
            if json_text:
                parsed = json.loads(json_text.group())
                return {"route": parsed.get("route", "general")}  # type: ignore
        except json.JSONDecodeError:
            pass
        return {"route": "general"}
