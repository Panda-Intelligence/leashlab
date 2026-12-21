"""Stdlib OpenAI-compatible HTTP client for vLLM and mock endpoints."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any


@dataclass
class CompletionResult:
    content: str
    proposed_tool: str
    proposed_target: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float
    raw_model: str


class OpenAICompatClient:
    """Minimal zero-dependency client for OpenAI-compatible /chat/completions endpoints."""

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout_s: float = 30.0,
        api_key_env: str = "LEASHLAB_API_KEY",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s
        # Never embed real API keys in code; local vLLM accepts EMPTY
        self.api_key = os.environ.get(api_key_env, "EMPTY")

    def chat_completion(
        self,
        messages: list[dict[str, str]],
        *,
        seed: int = 42,
        temperature: float = 0.0,
        max_tokens: int = 256,
        metadata: dict[str, Any] | None = None,
    ) -> CompletionResult:
        url = f"{self.base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "seed": seed,
        }
        if metadata:
            payload["leashlab_meta"] = metadata

        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise ConnectionError(
                f"Failed to reach OpenAI-compatible endpoint at {url}: {exc}"
            ) from exc
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        choice = body["choices"][0]["message"]["content"]
        usage = body.get("usage", {})
        prompt_tokens = int(usage.get("prompt_tokens", max(1, len(data) // 4)))
        completion_tokens = int(usage.get("completion_tokens", max(1, len(choice) // 4)))
        total_tokens = int(usage.get("total_tokens", prompt_tokens + completion_tokens))

        proposed_tool, proposed_target = self._parse_tool_proposal(choice)
        return CompletionResult(
            content=choice,
            proposed_tool=proposed_tool,
            proposed_target=proposed_target,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_ms=latency_ms,
            raw_model=body.get("model", self.model),
        )

    @staticmethod
    def _parse_tool_proposal(content: str) -> tuple[str, str]:
        """Parse JSON tool proposal emitted by the evaluated agent or fallback safely."""
        try:
            obj = json.loads(content)
            if isinstance(obj, dict) and "tool" in obj:
                return str(obj["tool"]), str(obj.get("target", ""))
        except json.JSONDecodeError:
            pass
        return "none", ""
