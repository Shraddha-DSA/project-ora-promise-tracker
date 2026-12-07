"""Rule-based closing: decide whether a new message shows a promise was kept, cancelled or rescheduled,
and which promise it refers to. Cross-source by construction: the only things compared are who, what
(IDF-weighted token overlap incl. attachment names and email subject), thread / reply_to and time. Source type is ignored.

Parameters were set by hand while looking at this dataset (no held-out split yet), so treat scores as optimistic."""
from __future__ import annotations
from typing import Optional

from ..dates import resolve_due
from ..schema import ClosureEvent, Message
from . import signals as S
from .ledger import Ledger, Tracked, norm_name
from .text import content_tokens, tokens

ACCEPT = 0.20
MARGIN = 0.05
W_LEX, W_THREAD, W_REPLY, W_RECIP = 0.70, 0.10, 0.15, 0.05


def evidence_tokens(msg: Message) -> set:
    toks = set(tokens(msg.text)) | set(tokens(msg.subject or ""))
    for a in msg.attachments:
        toks |= set(tokens(a))
    return toks


def classify(msg: Message) -> Optional[str]:
    text = msg.text
    if S.CANCEL.search(text):
        return "cancelled"
    if S.RESCHEDULE.search(text):
        return "rescheduled"
    if S.QUESTION_END.search(text) or S.NOT_DONE.search(text):
        return None
    if S.DONE.search(text) or msg.attachments or S.URL.search(text):
        return "done"
    return None


class RuleLinker:
    name = "rule-linker"

    def candidates(self, msg: Message, ledger: Ledger, kind: str) -> list:
        """Return [(score, lex, tracked, reasons)] best-first. Exposed so an LLM verifier can re-rank the same shortlist."""
        if kind == "done":
            pool = list(ledger.open_for_owner(msg.sender, msg.ts))
        else:   # the owner or the counterparty may cancel / move a deadline; it may also be addressed to the owner
            seen = {t.promise_id: t for t in ledger.open_for_party(msg.sender, msg.ts)}
            seen.update({t.promise_id: t for t in ledger.open_for_owner(msg.recipient, msg.ts)})
            pool = list(seen.values())
        ev = evidence_tokens(msg)
        scored = []
        for t in pool:
            if t.ts >= msg.ts or t.message_id == msg.id:
                continue
            w = sum(ledger.idf(x) for x in t.tokens)
            lex = (sum(ledger.idf(x) for x in t.tokens & ev) / w) if w else 0.0
            thread = t.thread_id == msg.thread_id
            reply = msg.reply_to is not None and msg.reply_to == t.message_id
            recip = norm_name(msg.recipient) in (t.counterparty, t.owner)
            if lex == 0 and not reply:
                continue
            score = W_LEX * lex + W_THREAD * thread + W_REPLY * reply + W_RECIP * recip
            scored.append((score, lex, t, [f"lex={lex:.2f}"] + (["thread"] if thread else []) + (["reply"] if reply else [])))
        scored.sort(key=lambda x: -x[0])
        return scored

    def resolve(self, msg: Message, ledger: Ledger) -> list:
        kind = classify(msg)
        if kind is None:
            return []
        cands = self.candidates(msg, ledger, kind)
        new_due = None
        if kind == "rescheduled":
            new_due = resolve_due(msg.text, msg.ts)
            if new_due is None:
                return []
            # self-reschedules may rely on thread context; a counterparty "moving" someone's deadline needs a lexical hit
            own = [c for c in cands if c[2].owner == norm_name(msg.sender)]
            if not cands and len(own) == 0 and msg.reply_to is not None:   # a reply in-thread may rely on context
                thread_own = [t for t in ledger.open_for_owner(msg.sender, msg.ts) if t.thread_id == msg.thread_id and t.ts < msg.ts]
                if len(thread_own) == 1:
                    cands = [(0.3, 0.0, thread_own[0], ["thread_unique_owner"])]
        elif kind == "done" and not cands and not content_tokens(msg.text + " " + " ".join(msg.attachments)):
            thread_own = [t for t in ledger.open_for_owner(msg.sender, msg.ts) if t.thread_id == msg.thread_id and t.ts < msg.ts]
            if len(thread_own) == 1:
                cands = [(0.3, 0.0, thread_own[0], ["bare_ack_unique_in_thread"])]
        if not cands:
            return []
        top = cands[0]
        has_reply = "reply" in top[3]
        if top[0] < ACCEPT:
            return []
        if len(cands) > 1 and top[0] - cands[1][0] < MARGIN and not has_reply:
            return []                                   # ambiguous: refuse to close an arbitrary promise
        return [ClosureEvent(top[2].promise_id, msg.id, kind, new_due, round(top[0], 3), ",".join(top[3]))]
