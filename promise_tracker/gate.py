"""Cheap high-recall pre-filter. Skips messages that contain no commitment-like cue so the (slow / paid)
model only sees plausible candidates. It is deliberately permissive: a false positive costs one model call,
a false negative loses a promise. evaluation reports its recall on the gold set (see run_evaluation.py)."""
from __future__ import annotations
import re
from .schema import ExtractResult, Message, Usage

_CUES = re.compile(
    r"i['’]?ll\b|\bi will\b|\bwill\b|\bi['’]?m going to\b|\bpromise\b|\bown\b|\btake (?:the|care|it)\b|\bcan take\b|"
    r"\bdunga\b|\bdungi\b|\blunga\b|\blungi\b|\bkarunga\b|\bkarungi\b|\brakhunga\b|\brakhungi\b|\bdeta (?:hun|hoon)\b|"
    r"\bkar dun|\bbhej dun|\bdekh l|\bdena\b|\bkaroonga\b|\bmain\b.*\b(?:kar|bhej|de|dekh)\b|"
    r"\bwe['’]?ll\b|\bsure\b|\bokay\b|\bhaan\b|\byes\b|\bfine\b|\bkal tak\b|\bby (?:eod|tomorrow|monday|tuesday|wednesday|thursday|friday)\b|"
    r"\bready rakh", re.I)


class Gate:
    def should_run(self, msg: Message) -> bool:
        return bool(_CUES.search(msg.text))


class GatedExtractor:
    """Wrap any extractor; messages the gate rejects return no promises at zero cost."""
    def __init__(self, inner, gate: Gate | None = None):
        self.inner, self.gate = inner, gate or Gate()
        self.name = inner.name + "+gate"
        self.skipped = 0
        self.seen = 0

    def extract(self, msg, context=()):
        self.seen += 1
        if not self.gate.should_run(msg):
            self.skipped += 1
            return ExtractResult(promises=[], usage=Usage())
        return self.inner.extract(msg, context)
