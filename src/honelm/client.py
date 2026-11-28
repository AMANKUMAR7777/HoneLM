"""Lightweight LLM client abstraction supporting Ollama and OpenAI-compatible endpoints."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import requests


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict)


class LLMClient(Protocol):
    model: str

    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        history: list[dict[str, str]] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        seed: int | None = None,
        stop: list[str] | None = None,
        format_json: bool = False,
    ) -> LLMResponse: ...


class OllamaClient:
    """HTTP client for local Ollama chat/generate APIs."""

    def __init__(
        self,
        model: str = "llama3.2:1b",
        base_url: str = "http://127.0.0.1:11434",
        timeout_s: float = 120.0,
        num_ctx: int = 4096,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.num_ctx = num_ctx
        self._session = requests.Session()

    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        history: list[dict[str, str]] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        seed: int | None = None,
        stop: list[str] | None = None,
        format_json: bool = False,
    ) -> LLMResponse:
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        if history:
            for turn in history:
                role = turn.get("role")
                content = turn.get("content")
                if role in ("user", "assistant") and content:
                    messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": prompt})

        options: dict[str, Any] = {
            "temperature": temperature,
            "num_predict": max_tokens,
            "num_ctx": self.num_ctx,
        }
        if seed is not None:
            options["seed"] = seed
        if stop:
            options["stop"] = stop

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": options,
        }
        if format_json:
            payload["format"] = "json"

        t0 = time.perf_counter()
        resp = self._session.post(
            f"{self.base_url}/api/chat",
            json=payload,
            timeout=self.timeout_s,
        )
        resp.raise_for_status()
        data = resp.json()
        dt_ms = (time.perf_counter() - t0) * 1000.0

        text = data.get("message", {}).get("content", "")
        return LLMResponse(
            text=text.strip(),
            prompt_tokens=int(data.get("prompt_eval_count") or 0),
            completion_tokens=int(data.get("eval_count") or 0),
            latency_ms=dt_ms,
            raw=data,
        )

    def health_check(self) -> bool:
        try:
            r = self._session.get(f"{self.base_url}/api/tags", timeout=5.0)
            return r.status_code == 200
        except requests.RequestException:
            return False

    def list_models(self) -> list[str]:
        """Return locally available Ollama model tags, or an empty list if unreachable."""
        try:
            r = self._session.get(f"{self.base_url}/api/tags", timeout=5.0)
            r.raise_for_status()
            models = r.json().get("models", [])
            return [str(m["name"]) for m in models if "name" in m]
        except (requests.RequestException, ValueError, KeyError):
            return []

    def list_loaded_models(self) -> list[str]:
        """Return model tags currently loaded in Ollama memory (/api/ps)."""
        try:
            r = self._session.get(f"{self.base_url}/api/ps", timeout=5.0)
            r.raise_for_status()
            models = r.json().get("models", [])
            return [str(m["name"]) for m in models if "name" in m]
        except (requests.RequestException, ValueError, KeyError):
            return []

    def unload_model(self, model: str | None = None) -> bool:
        """Unload a model from Ollama memory immediately via keep_alive=0."""
        target = model or self.model
        try:
            r = self._session.post(
                f"{self.base_url}/api/generate",
                json={"model": target, "keep_alive": 0},
                timeout=5.0,
            )
            return r.status_code == 200
        except requests.RequestException:
            return False
