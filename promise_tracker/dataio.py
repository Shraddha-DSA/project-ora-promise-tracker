from __future__ import annotations
import json
from collections import defaultdict, deque
from pathlib import Path
from typing import Iterable, Sequence

from .schema import Message

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def read_jsonl(path) -> list:
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


class Dataset:
    def __init__(self, data_dir: Path = DATA):
        self.dir = Path(data_dir)
        self.raw = read_jsonl(self.dir / "messages.jsonl")
        self.messages = sorted((Message.from_dict(d) for d in self.raw), key=lambda m: (m.ts, m.id))
        self.by_id = {m.id: m for m in self.messages}
        self.gold_promises = read_jsonl(self.dir / "gold_promises.jsonl")
        self.gold_closures = read_jsonl(self.dir / "gold_closures.jsonl")
        negs = read_jsonl(self.dir / "gold_negatives.jsonl")
        self.negative_tags = defaultdict(set)
        for n in negs:
            self.negative_tags[n["message_id"]].update(n["tags"])
        self.gold_by_msg = defaultdict(list)
        for p in self.gold_promises:
            self.gold_by_msg[p["message_id"]].append(p)

    def with_context(self, k: int = 3) -> Iterable[tuple]:
        """Yield (message, previous-k-messages-in-same-thread) in time order. O(1) per message."""
        win = defaultdict(lambda: deque(maxlen=k))
        for m in self.messages:
            yield m, list(win[m.thread_id])
            win[m.thread_id].append(m)


def format_context(context: Sequence[Message]) -> str:
    return "\n".join(f"[{c.ts:%H:%M} {c.sender} -> {c.recipient}] {c.text}" for c in context)
