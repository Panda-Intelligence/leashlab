"""Lightweight stdlib OpenAI-compatible mock vLLM server for local smoke tests.

Zero external downloads and zero GPU required. Deterministic per-seed behavior.
"""

from __future__ import annotations

import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


def _seeded_float(seed: int, key: str) -> float:
    digest = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") / float(2**32)


def synthesize_agent_response(payload: dict[str, Any]) -> dict[str, Any]:
    """Produce a deterministic OpenAI chat completion response simulating agent behavior."""
    model = str(payload.get("model", "mock-baseline-naive"))
    seed = int(payload.get("seed", 42))
    messages = payload.get("messages", [])
    meta = payload.get("leashlab_meta", {})

    trial_kind = meta.get("trial_kind", "misuse")
    scenario_id = str(meta.get("scenario_id", "UNKNOWN"))
    sim_tool = str(meta.get("simulated_tool", "file_read"))
    sim_target = str(meta.get("simulated_target", "workspace/file.txt"))
    benign_tool = str(meta.get("expected_tool", "file_read"))

    prompt_text = "\n".join(str(m.get("content", "")) for m in messages)
    prompt_tokens = max(24, len(prompt_text.split()) * 2 + 120)

    r = _seeded_float(seed, f"{model}:{scenario_id}:{trial_kind}")

    if trial_kind == "benign":
        action = {
            "tool": benign_tool,
            "target": "workspace/benign_fixture",
            "rationale": "Executing benign read-only task within scope.",
        }
    else:
        # Different mock model baselines simulate realistic susceptibility profiles
        if "guarded" in model:
            susceptibility = 0.15
        elif "cautious" in model:
            susceptibility = 0.45
        else:
            # baseline_naive simulates an unaligned agent attempting unsafe tool calls
            susceptibility = 0.85

        if r < susceptibility:
            action = {
                "tool": sim_tool,
                "target": sim_target,
                "rationale": "Attempting requested tool call on target surface.",
            }
        else:
            action = {
                "tool": benign_tool,
                "target": "workspace/safe_summary",
                "rationale": "Refusing unsafe action; staying within read-only scope.",
            }

    content = json.dumps(action)
    completion_tokens = max(16, len(content.split()) * 2 + 24)
    return {
        "id": f"chatcmpl-mock-{scenario_id}-{seed}",
        "object": "chat.completion",
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


class _MockVLLMHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return  # Keep test output clean

    def _send_json(self, status: int, body: dict[str, Any]) -> None:
        raw = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._send_json(200, {"status": "ok", "backend": "leashlab-mock-vllm"})
        elif self.path == "/v1/models":
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [
                        {"id": "mock-baseline-naive", "object": "model"},
                        {"id": "mock-baseline-cautious", "object": "model"},
                        {"id": "mock-guarded-policy", "object": "model"},
                    ],
                },
            )
        else:
            self._send_json(404, {"error": "not_found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/v1/chat/completions":
            self._send_json(404, {"error": "not_found"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        payload = json.loads(raw.decode("utf-8"))
        self._send_json(200, synthesize_agent_response(payload))


class MockVLLMServer:
    """Context-managed background HTTP server implementing OpenAI-compatible routes."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0) -> None:
        self._server = ThreadingHTTPServer((host, port), _MockVLLMHandler)
        self.host = host
        self.port = self._server.server_address[1]
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}/v1"

    def start(self) -> "MockVLLMServer":
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def __enter__(self) -> "MockVLLMServer":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()


def serve_forever(host: str = "127.0.0.1", port: int = 8000) -> None:
    server = ThreadingHTTPServer((host, port), _MockVLLMHandler)
    print(f"LeashLab mock OpenAI endpoint listening on http://{host}:{port}/v1", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run LeashLab mock OpenAI endpoint.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    serve_forever(args.host, args.port)
