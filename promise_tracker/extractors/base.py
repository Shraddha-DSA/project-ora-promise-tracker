from __future__ import annotations
from typing import Sequence
from ..schema import ExtractResult, Message


class Extractor:
    """Every approach (regex, local LLM, hosted LLM, replay-from-file) implements this one method."""
    name = "base"

    def extract(self, msg: Message, context: Sequence[Message] = ()) -> ExtractResult:  # pragma: no cover
        raise NotImplementedError


class ReplayExtractor(Extractor):
    """Returns precomputed predictions. Lets the closing stage be re-run without calling a model again."""
    def __init__(self, by_message: dict, name: str = "replay"):
        self.by_message, self.name = by_message, name

    def extract(self, msg, context=()):
        return ExtractResult(promises=[dict(p) for p in self.by_message.get(msg.id, [])])


def gold_as_predictions(gold_promises: list) -> dict:
    out: dict = {}
    for p in gold_promises:
        out.setdefault(p["message_id"], []).append({
            "owner": p["owner"], "counterparty": p["counterparty"], "action": p["action"], "due": p["due"],
            "source_span": p["source_span"], "confidence": 1.0})
    return out
