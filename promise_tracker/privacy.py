"""Redaction applied to what leaves the machine (hosted-model prompts). Local models never need it.
Masks emails, phone-like numbers and URLs; optionally reduces attachment names to their extension (names often carry client names).
Person names are NOT masked: the extractor needs them to decide owner and counterparty.
Cost (measured in tests/ and README): attachment-name redaction removes a signal the closing stage relies on."""
from __future__ import annotations
import dataclasses
import re
from typing import Sequence

from .extractors.base import Extractor
from .extractors.llm import repair_span
from .schema import ExtractResult, Message

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_URL = re.compile(r"https?://\S+")
_PHONE = re.compile(r"(?<![\w-])\+?\d(?:[\s-]?\d){9,13}(?![\w-])")


def redact_text(s):
    if not s:
        return s
    return _PHONE.sub("[PHONE]", _URL.sub("[URL]", _EMAIL.sub("[EMAIL]", s)))


def redact_message(m: Message, attachments: bool = False) -> Message:
    att = tuple("attachment." + a.rsplit(".", 1)[-1] if "." in a else "attachment" for a in m.attachments) if attachments else m.attachments
    return dataclasses.replace(m, text=redact_text(m.text), subject=redact_text(m.subject), attachments=att)


class RedactingExtractor(Extractor):
    """Wraps any extractor: it sees only redacted text; spans are mapped back to the original message."""
    def __init__(self, inner, attachments: bool = True):
        self.inner, self.attachments = inner, attachments
        self.name = inner.name + "+redact"

    def extract(self, msg: Message, context: Sequence[Message] = ()) -> ExtractResult:
        res = self.inner.extract(redact_message(msg, self.attachments), [redact_message(c, self.attachments) for c in context])
        kept = []
        for p in res.promises:
            span = repair_span(p.get("source_span", ""), msg.text)
            if span is None:
                res.notes.append("dropped: span not mappable to original after redaction")
                continue
            kept.append({**p, "source_span": span})
        res.promises = kept
        return res
