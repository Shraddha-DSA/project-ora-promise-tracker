from __future__ import annotations
import difflib
import json
import re
from typing import Sequence

from ..dates import resolve_due
from ..llm.backends import BackendError, BackendUnavailable
from ..llm.prompts import EXTRACT_SYSTEM, SCHEMA, extract_user_prompt
from ..schema import ExtractResult, Message, Usage
from .base import Extractor

_I = {"i", "me", "main", "mai", "myself"}


def parse_json(text: str):
    t = re.sub(r"^```(?:json)?|```$", "", (text or "").strip(), flags=re.M).strip()
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", t, re.S)
        if m:
            return json.loads(m.group(0))
        raise


def repair_span(span: str, text: str):
    """Make source_span an exact substring of the message, or return None. Small models paraphrase or add quotes."""
    if not span:
        return None
    if span in text:
        return span
    s = span.strip().strip("\"'“”")
    i = text.lower().find(s.lower())
    if i >= 0:
        return text[i:i + len(s)]
    sm = difflib.SequenceMatcher(None, text.lower(), s.lower(), autojunk=False)
    blk = sm.find_longest_match(0, len(text), 0, len(s))
    if blk.size >= 0.7 * len(s):
        return text[blk.a: blk.a + blk.size].strip()
    best, score = None, 0.0
    for sent in re.findall(r"[^.!?\n]+", text):
        r = difflib.SequenceMatcher(None, sent.lower().strip(), s.lower()).ratio()
        if r > score:
            best, score = sent.strip(), r
    return best if score >= 0.6 else None


def normalise(data, msg: Message, min_conf: float = 0.0):
    notes, out = [], []
    items = data.get("promises") if isinstance(data, dict) else data
    if not isinstance(items, list):
        return [], ["output has no 'promises' list"]
    for it in items:
        if not isinstance(it, dict):
            notes.append("non-object item dropped")
            continue
        span = repair_span(str(it.get("source_span") or ""), msg.text)
        if span is None:
            notes.append(f"dropped: span not found in message: {str(it.get('source_span'))[:50]!r}")
            continue
        if span != str(it.get("source_span")).strip():
            notes.append("span repaired")
        owner = str(it.get("owner") or "").strip()
        if not owner or owner.lower() in _I:
            owner = msg.sender
        else:                                       # snap "ravi" / "Ravi K" to a known participant
            for n in (msg.sender, msg.recipient):
                if owner.lower() == n.lower() or owner.lower().startswith(n.lower() + " "):
                    owner = n
        try:
            conf = max(0.0, min(1.0, float(it.get("confidence", 0.5))))
        except (TypeError, ValueError):
            conf = 0.5
        if conf < min_conf:
            continue
        due_text = it.get("due_text") if it.get("due_text") not in ("", "null", "None") else None
        out.append({"owner": owner, "counterparty": str(it.get("counterparty") or msg.recipient).strip() or msg.recipient,
                    "action": str(it.get("action") or "").strip(), "due_text": due_text,
                    "due": resolve_due(due_text, msg.ts) if due_text else resolve_due(span, msg.ts),
                    "source_span": span, "confidence": conf})
    return out, notes


class LLMExtractor(Extractor):
    """Prompted LLM extractor. Works with any backend that has complete(system, user, schema)."""
    def __init__(self, backend, context_k: int = 3, min_conf: float = 0.0):
        self.backend, self.context_k, self.min_conf = backend, context_k, min_conf
        self.name = backend.name

    def extract(self, msg: Message, context: Sequence[Message] = ()) -> ExtractResult:
        ctx = list(context)[-self.context_k:] if self.context_k else []
        user = extract_user_prompt(msg, ctx)
        res, usage = ExtractResult(), Usage()
        for attempt in (0, 1):                       # one retry on malformed JSON
            try:
                c = self.backend.complete(EXTRACT_SYSTEM, user if attempt == 0 else user + "\n\nReturn valid JSON only.", SCHEMA)
            except BackendUnavailable:
                raise
            except BackendError as e:
                res.error = str(e)
                break
            usage.add(Usage(c.prompt_tokens, c.completion_tokens, c.latency_ms, c.cached, 1))
            try:
                res.promises, res.notes = normalise(parse_json(c.text), msg, self.min_conf)
                res.error = None
                break
            except (json.JSONDecodeError, ValueError) as e:
                res.error = f"bad JSON: {e}"
        res.usage = usage
        return res
