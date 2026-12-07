"""Promise ledger: the state machine (open -> done | cancelled; rescheduled stays open) with per-party indexes,
so finding the promises an incoming message could close is O(#open promises of that person), not O(all promises)."""
from __future__ import annotations
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional

from ..schema import ClosureEvent, Message
from .text import tokens


def norm_name(s: str) -> str:
    return (s or "").strip().lower()


@dataclass
class Tracked:
    promise_id: str
    message_id: str
    thread_id: str
    source: str
    owner: str
    counterparty: str
    action: str
    span: str
    due: Optional[str]
    ts: datetime
    tokens: frozenset
    status: str = "open"
    evidence_id: Optional[str] = None
    history: list = field(default_factory=list)


class Ledger:
    def __init__(self, horizon: timedelta = timedelta(days=30)):
        self.horizon = horizon
        self.items: dict = {}
        self._by_owner: dict = defaultdict(dict)
        self._by_cp: dict = defaultdict(dict)
        self._by_thread: dict = defaultdict(dict)
        self._df: Counter = Counter()
        self._n = 0

    def add(self, pid: str, msg: Message, pred: dict) -> Tracked:
        toks = frozenset(tokens(pred.get("action", "")) + tokens(pred.get("source_span", "")))
        t = Tracked(pid, msg.id, msg.thread_id, msg.source, norm_name(pred.get("owner") or msg.sender),
                    norm_name(pred.get("counterparty") or msg.recipient), pred.get("action", ""), pred.get("source_span", ""),
                    pred.get("due"), msg.ts, toks)
        self.items[pid] = t
        self._by_owner[t.owner][pid] = t
        self._by_cp[t.counterparty][pid] = t
        self._by_thread[t.thread_id][pid] = t
        self._n += 1
        for tok in toks:
            self._df[tok] += 1
        return t

    def idf(self, tok: str) -> float:
        return 1.0 + math.log((self._n + 1) / (self._df.get(tok, 0) + 1))

    def _live(self, bucket: dict, now: datetime):
        for t in list(bucket.values()):
            if now - t.ts > self.horizon:           # stale: stop considering (kept in `items` for audit)
                t.status = "stale"
                self._drop(t)
            else:
                yield t

    def open_for_owner(self, name: str, now: datetime):
        return self._live(self._by_owner[norm_name(name)], now)

    def open_for_party(self, name: str, now: datetime):
        seen = {}
        for b in (self._by_owner[norm_name(name)], self._by_cp[norm_name(name)]):
            for t in self._live(b, now):
                seen[t.promise_id] = t
        return list(seen.values())

    def open_in_thread(self, thread_id: str, now: datetime):
        return self._live(self._by_thread[thread_id], now)

    def _drop(self, t: Tracked) -> None:
        self._by_owner[t.owner].pop(t.promise_id, None)
        self._by_cp[t.counterparty].pop(t.promise_id, None)
        self._by_thread[t.thread_id].pop(t.promise_id, None)

    def apply(self, ev: ClosureEvent) -> None:
        t = self.items[ev.promise_id]
        t.history.append((ev.status, ev.message_id, ev.new_due))
        if ev.status == "rescheduled":
            t.due = ev.new_due or t.due
            return
        t.status, t.evidence_id = ev.status, ev.message_id
        self._drop(t)

    def snapshot(self) -> list:
        return [{"promise_id": t.promise_id, "message_id": t.message_id, "owner": t.owner, "counterparty": t.counterparty,
                 "action": t.action, "due": t.due, "status": t.status, "evidence": t.evidence_id, "history": t.history}
                for t in self.items.values()]
