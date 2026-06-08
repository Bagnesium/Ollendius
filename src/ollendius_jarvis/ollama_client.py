from __future__ import annotations

import json
from collections.abc import Iterator
from http.client import RemoteDisconnected
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class OllamaError(RuntimeError):
    """Raised when Ollama cannot complete a request."""


class OllamaClient:
    def __init__(self, host: str = "http://localhost:11434", timeout: float = 120.0) -> None:
        host = host.rstrip("/")
        self.api_base = host if host.endswith("/api") else f"{host}/api"
        self.timeout = timeout

    def _url(self, path: str) -> str:
        if not path.startswith("/"):
            path = f"/{path}"
        return f"{self.api_base}{path}"

    def _request_json(self, method: str, path: str, payload: dict[str, Any] | None = None) -> Any:
        data = None
        headers = {"Accept": "application/json"}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = Request(self._url(path), data=data, headers=headers, method=method)
        try:
            with urlopen(request, timeout=self.timeout) as response:
                raw = response.read().decode("utf-8")
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise OllamaError(f"Ollama HTTP {exc.code}: {detail}") from exc
        except (ConnectionError, RemoteDisconnected, TimeoutError, URLError) as exc:
            raise OllamaError(
                f"Could not reach Ollama at {self.api_base}. Is `ollama serve` running?"
            ) from exc
        if not raw:
            return None
        return json.loads(raw)

    def _stream_json(self, path: str, payload: dict[str, Any]) -> Iterator[dict[str, Any]]:
        request = Request(
            self._url(path),
            data=json.dumps(payload).encode("utf-8"),
            headers={"Accept": "application/json", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                for raw_line in response:
                    line = raw_line.decode("utf-8").strip()
                    if line:
                        yield json.loads(line)
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise OllamaError(f"Ollama HTTP {exc.code}: {detail}") from exc
        except (ConnectionError, RemoteDisconnected, TimeoutError, URLError) as exc:
            raise OllamaError(
                f"Could not reach Ollama at {self.api_base}. Is `ollama serve` running?"
            ) from exc

    def list_models(self) -> list[str]:
        payload = self._request_json("GET", "/tags")
        models = payload.get("models", []) if isinstance(payload, dict) else []
        names = [str(model.get("name")) for model in models if isinstance(model, dict)]
        return sorted(name for name in names if name)

    def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        stream: bool = False,
        response_format: str | dict[str, Any] | None = None,
        options: dict[str, Any] | None = None,
        think: bool | str | None = None,
    ) -> Any:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": stream,
        }
        if tools:
            payload["tools"] = tools
        if response_format is not None:
            payload["format"] = response_format
        if options:
            payload["options"] = options
        if think is not None:
            payload["think"] = think
        if stream:
            return self._stream_json("/chat", payload)
        return self._request_json("POST", "/chat", payload)

    def pull_model(self, model: str) -> Iterator[dict[str, Any]]:
        yield from self._stream_json("/pull", {"model": model, "stream": True})
