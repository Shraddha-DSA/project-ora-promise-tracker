"""Model backends behind one method: complete(system, user, schema) -> Completion.
Standard library only (urllib). Retries 429/5xx with exponential backoff; reports real token counts.
API request shapes were verified against local mock servers in tests/, NOT against the live services in this repo's
CI -- run the evaluation once with real credentials before trusting the numbers."""
from __future__ import annotations
import json
import os
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass


class BackendError(RuntimeError):
    pass


class BackendUnavailable(BackendError):
    """Cannot reach the server or no credentials: the system is skipped rather than scored as zero."""


@dataclass
class Completion:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    cached: bool = False


def post_json(url: str, payload: dict, headers: dict | None = None, timeout: float = 120, retries: int = 3,
              backoff: float = 0.5, sleep=time.sleep) -> dict:
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **(headers or {})})
    last = None
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:                       # never include the URL: it may carry a key
            body = e.read()[:300].decode("utf-8", "replace")
            if e.code in (429, 500, 502, 503, 504) and attempt < retries:
                wait = backoff * 2 ** attempt
                if e.code == 429 and e.headers:
                    ra = e.headers.get("Retry-After")
                    if ra:
                        try:
                            wait = min(15.0, max(wait, float(ra)))
                        except ValueError:
                            pass
                sleep(wait)
                last = f"HTTP {e.code}"
                continue
            raise BackendError(f"HTTP {e.code}: {body}")
        except urllib.error.URLError as e:
            if isinstance(e.reason, ConnectionRefusedError):
                raise BackendUnavailable("connection refused (is the server running?)")
            if attempt == retries:
                raise BackendUnavailable(f"network error: {e.reason}")
            sleep(backoff * 2 ** attempt)
        except (TimeoutError, socket.timeout):
            if attempt == retries:
                raise BackendError("timeout")
            sleep(backoff * 2 ** attempt)
    raise BackendError(last or "failed")


class OllamaBackend:
    """Local small model through Ollama's native /api/chat (CPU-only if the host has no GPU)."""
    def __init__(self, model: str | None = None, host: str | None = None, num_ctx: int = 1536, num_predict: int = 180,
                 timeout: float = 300):
        self.model = model or os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
        self.host = (host or os.getenv("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        if not self.host.startswith("http"):
            self.host = "http://" + self.host
        self._active_host = None
        self.num_ctx, self.num_predict, self.timeout = num_ctx, num_predict, timeout
        self.name = f"ollama:{self.model}"
        self.kind = "local"

    def _candidate_hosts(self) -> list[str]:
        if self._active_host is not None:
            return [self._active_host]
        # On Windows, 'localhost' resolves ::1 before 127.0.0.1 and adds ~1-2s TCP fallback delay per call.
        if self.host.startswith("http://localhost:") or self.host == "http://localhost":
            v4 = self.host.replace("http://localhost", "http://127.0.0.1", 1)
            return [v4, self.host]
        return [self.host]

    def complete(self, system: str, user: str, schema: dict | None = None) -> Completion:
        payload = {"model": self.model, "stream": False, "keep_alive": "30m",
                   "format": schema or "json",
                   "options": {"temperature": 0, "seed": 0, "num_ctx": self.num_ctx, "num_predict": self.num_predict},
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        t = time.perf_counter()
        hosts = self._candidate_hosts()
        raw = None
        for idx, base in enumerate(hosts):
            try:
                raw = post_json(base + "/api/chat", payload, timeout=self.timeout)
                self._active_host = base
                break
            except BackendUnavailable:
                if idx + 1 < len(hosts):
                    continue
                raise
            except BackendError as e:
                if schema and "HTTP 400" in str(e):                    # older Ollama without JSON-schema `format`
                    payload["format"] = "json"
                    raw = post_json(base + "/api/chat", payload, timeout=self.timeout)
                    self._active_host = base
                    break
                raise
        ms = (time.perf_counter() - t) * 1000
        try:
            return Completion(raw["message"]["content"], int(raw.get("prompt_eval_count", 0)), int(raw.get("eval_count", 0)), ms)
        except (KeyError, TypeError):
            raise BackendError(f"unexpected Ollama response: {str(raw)[:200]}")


class GeminiBackend:
    """Hosted LLM through the Gemini REST API. Key is read from GEMINI_API_KEY and sent in a header, never in the URL."""
    def __init__(self, model: str | None = None, api_key: str | None = None, base_url: str | None = None, timeout: float = 120):
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        self.key = api_key or os.getenv("GEMINI_API_KEY")
        self.base = (base_url or os.getenv("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta")).rstrip("/")
        self.timeout = timeout
        self.name = f"gemini:{self.model}"
        self.kind = "hosted"

    def complete(self, system: str, user: str, schema: dict | None = None) -> Completion:
        if not self.key:
            raise BackendUnavailable("GEMINI_API_KEY is not set")
        cfg = {"temperature": 0, "responseMimeType": "application/json", "maxOutputTokens": 256}
        if "2.5" in self.model and "pro" not in self.model:
            cfg["thinkingConfig"] = {"thinkingBudget": 0}            # no hidden reasoning tokens: cheaper, faster, comparable
        payload = {"systemInstruction": {"parts": [{"text": system}]},
                   "contents": [{"role": "user", "parts": [{"text": user}]}], "generationConfig": cfg}
        t = time.perf_counter()
        raw = post_json(f"{self.base}/models/{self.model}:generateContent", payload, headers={"x-goog-api-key": self.key}, timeout=self.timeout)
        ms = (time.perf_counter() - t) * 1000
        try:
            parts = raw["candidates"][0]["content"]["parts"]
            text = "".join(p.get("text", "") for p in parts)
        except (KeyError, IndexError, TypeError):
            raise BackendError(f"unexpected Gemini response: {str(raw)[:200]}")
        u = raw.get("usageMetadata", {})
        return Completion(text, int(u.get("promptTokenCount", 0)),
                          int(u.get("candidatesTokenCount", 0)) + int(u.get("thoughtsTokenCount", 0)), ms)
