"""Streaming orchestrator: feed messages in time order; get promise and closure events out.
Per-message cost is independent of history size (ledger is indexed by party/thread)."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Sequence

from .closing.ledger import Ledger
from .schema import ClosureEvent, Message


@dataclass
class StepResult:
    promises: list = field(default_factory=list)     # [(promise_id, prediction dict)]
    closures: list = field(default_factory=list)     # [ClosureEvent]
    extract_result: object = None


class Tracker:
    def __init__(self, extractor, linker, ledger: Ledger | None = None):
        self.extractor, self.linker = extractor, linker
        self.ledger = ledger or Ledger()

    def process(self, msg: Message, context: Sequence[Message] = ()) -> StepResult:
        res = StepResult()
        # 1) does this message resolve something that was already promised? (checked BEFORE adding its own promises)
        res.closures = list(self.linker.resolve(msg, self.ledger))
        for ev in res.closures:
            self.ledger.apply(ev)
        # 2) extract new promises; a cancel / reschedule message is not itself a new promise
        er = self.extractor.extract(msg, context)
        res.extract_result = er
        if not any(e.status in ("cancelled", "rescheduled") for e in res.closures):
            for k, p in enumerate(er.promises):
                pid = f"{msg.id}#{k}"
                self.ledger.add(pid, msg, p)
                res.promises.append((pid, p))
        return res
