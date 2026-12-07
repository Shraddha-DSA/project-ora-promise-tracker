from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from .dates import TZ


@dataclass(frozen=True)
class Message:
    id: str
    source: str            # whatsapp | email | call
    thread_id: str
    sender: str
    recipient: str
    ts: datetime           # timezone-aware
    text: str
    subject: Optional[str] = None
    attachments: tuple = ()
    reply_to: Optional[str] = None

    @staticmethod
    def from_dict(d: dict) -> "Message":
        ts = datetime.fromisoformat(d["timestamp"])
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=TZ)
        return Message(id=d["message_id"], source=d["source"], thread_id=d["thread_id"], sender=d["sender"],
                       recipient=d["recipient"], ts=ts.astimezone(TZ), text=d["text"], subject=d.get("subject"),
                       attachments=tuple(d.get("attachments") or ()), reply_to=d.get("reply_to"))


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    cached: bool = False
    calls: int = 0

    def add(self, o: "Usage") -> None:
        self.prompt_tokens += o.prompt_tokens
        self.completion_tokens += o.completion_tokens
        self.latency_ms += o.latency_ms
        self.calls += o.calls
        self.cached = self.cached or o.cached


@dataclass
class ExtractResult:
    """One extractor call. `promises` use the required output schema:
    owner, counterparty, action, due, source_span, confidence (+ due_text for debugging)."""
    promises: list = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    notes: list = field(default_factory=list)   # repairs / dropped items / parse problems
    error: Optional[str] = None


@dataclass
class ClosureEvent:
    promise_id: str
    message_id: str
    status: str                 # done | cancelled | rescheduled
    new_due: Optional[str] = None
    score: float = 0.0
    reason: str = ""
