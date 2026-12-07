"""On-disk response cache (sqlite). Makes evaluation reproducible and free to re-run: a cached call returns the
stored text, token counts and the ORIGINAL latency, so replayed latency numbers stay honest."""
from __future__ import annotations
import hashlib
import json
import sqlite3
import threading
import time

from .backends import Completion

PROMPT_VERSION = "v3"


class ResponseCache:
    def __init__(self, path):
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS c (k TEXT PRIMARY KEY, text TEXT, pt INT, ct INT, ms REAL, backend TEXT, ts REAL)")
        self.lock = threading.Lock()

    def close(self) -> None:
        """Close the SQLite connection; required before temporary-directory cleanup on Windows."""
        with self.lock:
            if self.db is not None:
                self.db.close()
                self.db = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    @staticmethod
    def key(backend: str, system: str, user: str, schema) -> str:
        return hashlib.sha256(json.dumps([PROMPT_VERSION, backend, system, user, schema], sort_keys=True).encode()).hexdigest()

    def get(self, k: str):
        with self.lock:
            r = self.db.execute("SELECT text, pt, ct, ms FROM c WHERE k=?", (k,)).fetchone()
        return Completion(r[0], r[1], r[2], r[3], cached=True) if r else None

    def put(self, k: str, backend: str, c: Completion) -> None:
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO c VALUES (?,?,?,?,?,?,?)", (k, c.text, c.prompt_tokens, c.completion_tokens, c.latency_ms, backend, time.time()))
            self.db.commit()


class CachedBackend:
    """mode: readwrite (default) | readonly (never call the model; miss -> BackendUnavailable) | off."""
    def __init__(self, inner, cache: ResponseCache | None, mode: str = "readwrite"):
        self.inner, self.cache, self.mode = inner, cache, mode if cache else "off"
        self.name, self.model, self.kind = inner.name, inner.model, inner.kind

    def complete(self, system, user, schema=None) -> Completion:
        if self.mode == "off":
            return self.inner.complete(system, user, schema)
        k = ResponseCache.key(self.inner.name, system, user, schema)
        hit = self.cache.get(k)
        if hit:
            return hit
        if self.mode == "readonly":
            from .backends import BackendUnavailable
            raise BackendUnavailable("response not in cache (readonly mode)")
        c = self.inner.complete(system, user, schema)
        self.cache.put(k, self.inner.name, c)
        return c
