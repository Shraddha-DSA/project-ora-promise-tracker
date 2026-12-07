"""LLM closing verifier. Cheap cue gate + rule-based shortlist, then the model picks the promise and status.
Same interface as RuleLinker, so a hosted or local model can be swapped in without touching the pipeline."""
from __future__ import annotations
import json

from ..dates import resolve_due
from ..extractors.llm import parse_json
from ..llm.backends import BackendError, BackendUnavailable
from ..llm.prompts import LINK_SCHEMA, LINK_SYSTEM, link_user_prompt
from ..schema import ClosureEvent, Message, Usage
from .ledger import Ledger, norm_name
from .linker import classify, evidence_tokens


class LLMLinker:
    def __init__(self, backend, shortlist: int = 3):
        self.backend, self.k = backend, shortlist
        self.name = "llm-linker:" + backend.name
        self.usage = Usage()
        self.errors = []

    def _shortlist(self, msg: Message, ledger: Ledger, kind: str | None = None) -> list:
        if kind == "done":
            pool = [t for t in ledger.open_for_owner(msg.sender, msg.ts) if t.ts < msg.ts]
        else:
            seen = {t.promise_id: t for t in ledger.open_for_party(msg.sender, msg.ts)}
            seen.update({t.promise_id: t for t in ledger.open_for_owner(msg.recipient, msg.ts)})
            pool = [t for t in seen.values() if t.ts < msg.ts]
        ev = evidence_tokens(msg)
        pool.sort(key=lambda t: -sum(ledger.idf(x) for x in t.tokens & ev))
        return pool[: self.k]

    def resolve(self, msg: Message, ledger: Ledger) -> list:
        kind = classify(msg)
        if kind is None:                       # no completion / cancel / move cue: do not spend a model call
            return []
        cands = self._shortlist(msg, ledger, kind)
        if not cands:
            return []
        try:
            c = self.backend.complete(LINK_SYSTEM, link_user_prompt(msg, cands), LINK_SCHEMA)
        except BackendUnavailable:
            raise
        except BackendError as e:
            self.errors.append(f"{msg.id}: {e}")
            return []
        self.usage.add(Usage(c.prompt_tokens, c.completion_tokens, c.latency_ms, c.cached, 1))
        try:
            d = parse_json(c.text)
        except (json.JSONDecodeError, ValueError):
            self.errors.append(f"{msg.id}: bad JSON")
            return []
        status, tid = str(d.get("status", "none")).lower(), d.get("target_id")
        if status not in ("done", "cancelled", "rescheduled") or tid not in {t.promise_id for t in cands}:
            return []
        new_due = None
        if status == "rescheduled":
            new_due = resolve_due(d.get("new_due_text") or msg.text, msg.ts)
            if new_due is None:
                return []
        return [ClosureEvent(tid, msg.id, status, new_due, 1.0, "llm")]
