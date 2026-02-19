from __future__ import annotations

import os
from typing import Any

import httpx


class OllamaLLM:
    """
    Local LLM via Ollama (free, runs on your machine).
    Env:
      - OLLAMA_BASE_URL (default http://127.0.0.1:11434)
      - OLLAMA_MODEL (default llama3.2:3b)
    """

    def __init__(self) -> None:
        self.base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
        self.model = os.getenv("OLLAMA_MODEL", "llama3.2:3b")

    async def generate(self, *, prompt: str, temperature: float = 0.2) -> str:
        url = f"{self.base_url}/api/generate"
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature},
        }

        timeout = httpx.Timeout(connect=10.0, read=120.0, write=30.0, pool=10.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            r = await client.post(url, json=payload)
            r.raise_for_status()
            data = r.json()
            text = (data.get("response") or "").strip()
            if not text:
                raise RuntimeError("Ollama returned empty response.")
            return text

