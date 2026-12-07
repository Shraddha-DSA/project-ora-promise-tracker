"""Offline regex baseline (English + Hinglish). Zero dependencies, ~microseconds per message.
It was developed while looking at this dataset, so its scores are optimistic and it is NOT a substitute
for the small-LLM vs hosted-LLM comparison; it exists to (a) make the pipeline testable offline and
(b) give the models a floor to beat."""
from __future__ import annotations
import re
from typing import Sequence

from ..dates import resolve_due
from ..schema import ExtractResult, Message
from .base import Extractor

HEDGE = re.compile(r"i['’]?ll try|i will try|try to|if i get time|no guarantees|can['’]?t promise|cannot promise|"
                   r"not promising|\bmight\b|\bmaybe\b|koshish|dekhta h|pakka nahi|not sure|i['’]?ll see", re.I)
SARCASM = re.compile(r"in my dreams|🙄|yeah right", re.I)
FILLER = re.compile(r"^(?:(?:yes|yeah|sure|okay|ok|fine|haan(?: haan)?|great|and|also|so|first thing|aur sun|oh sure)\b[,.]?\s*)+", re.I)
EN = re.compile(r"\b(?:i['’]?ll|i will|i promise i['’]?ll|i['’]?m going to)\s+(?!be\b|see\b)", re.I)
BARE_WILL = re.compile(r"^will\s+(?!do\b)\w+", re.I)
HIN = re.compile(r"\b(?:dunga|dungi|lunga|lungi|karunga|karungi|rakhunga|rakhungi)\b|\bdeta (?:hun|hoon)\b", re.I)
SPLIT_AND = re.compile(r"\s+and\s+(?=i['’]?ll\b|i will\b)", re.I)
SENT = re.compile(r"[^.!?;—\n]+[.!?;—]?")
TAIL = re.compile(r"\s+(?:by|before|tomorrow|tonight|today|in\s+\w+\s+(?:minutes?|hours?)|within|on|kal|aaj|parso|next)\b.*$", re.I)
LEAD = re.compile(r"^(?:i['’]?ll|i will|i promise i['’]?ll|i['’]?m going to|will|main)\s+(?:also\s+|definitely\s+)?", re.I)


class RuleExtractor(Extractor):
    name = "rules"

    def extract(self, msg: Message, context: Sequence[Message] = ()) -> ExtractResult:
        out = []
        if SARCASM.search(msg.text):          # irony marks the whole message, which the sentence splitter would cut apart
            return ExtractResult(promises=[])
        for sm in SENT.finditer(msg.text):
            sent = sm.group(0)
            body = sent.rstrip(" .!?;—")
            if HEDGE.search(body):
                continue
            lead = FILLER.match(body)
            start = lead.end() if lead else 0
            body = body[start:]
            for part in SPLIT_AND.split(body):
                m = EN.search(part)
                if m:
                    span = part[m.start():].strip()
                elif BARE_WILL.match(part) or HIN.search(part):
                    span = part.strip()
                else:
                    continue
                if not span:
                    continue
                action = TAIL.sub("", LEAD.sub("", span)).strip(" ,") or span
                out.append({"owner": msg.sender, "counterparty": msg.recipient, "action": action,
                            "due": resolve_due(span, msg.ts), "source_span": span, "confidence": 0.6})
        return ExtractResult(promises=out)
