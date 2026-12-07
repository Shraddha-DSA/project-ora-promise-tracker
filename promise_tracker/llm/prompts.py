"""Prompts. The few-shot examples are written independently of the evaluation corpus (different people, topics and
phrasing) so the models are scored zero/few-shot, not on memorised test items."""
from __future__ import annotations
from typing import Sequence

from ..schema import Message

SCHEMA = {"type": "object", "required": ["promises"], "properties": {"promises": {"type": "array", "items": {
    "type": "object", "required": ["owner", "counterparty", "action", "due_text", "source_span", "confidence"],
    "properties": {"owner": {"type": "string"}, "counterparty": {"type": "string"}, "action": {"type": "string"},
                   "due_text": {"type": ["string", "null"]}, "source_span": {"type": "string"}, "confidence": {"type": "number"}}}}}}

EXTRACT_SYSTEM = """Extract explicit PROMISES from one message (English/Hindi/Hinglish). A promise is a firm first-person commitment to do a specific task for someone.

Include: "I'll send it", "main kal bhej dunga", "will do" (replying to a request), taking an unowned task ("I'll take it"), event-triggered ("once CI passes"). One item per commitment; if asking someone else, the promise is asking.
Exclude (return {"promises":[]}): hedges ("I'll try", "might", "koshish", "if I get time"), unowned wishes ("someone/we should"), requests/questions ("please send", "can you?"), sarcasm, third-party plans, done/status updates, cancellations, deadline-moves ("instead of Friday").

Fields: owner (speaker), counterparty (recipient/named person), action (short imperative), due_text (exact deadline words from message/context or null; do NOT compute dates), source_span (exact substring of message), confidence (0..1).

Examples:
Priya->Sam: "Sure, I'll mail you the quote by 5 today." -> {"promises":[{"owner":"Priya","counterparty":"Sam","action":"Email the quote","due_text":"by 5 today","source_span":"I'll mail you the quote by 5 today","confidence":0.95}]}
Arjun->Meera: "Bhai kal subah tak slides bhej dunga" -> {"promises":[{"owner":"Arjun","counterparty":"Meera","action":"Send the slides","due_text":"kal subah tak","source_span":"kal subah tak slides bhej dunga","confidence":0.95}]}
Ctx [Sam->Priya] Can you send logs? | Priya->Sam: "Will do, by tomorrow." -> {"promises":[{"owner":"Priya","counterparty":"Sam","action":"Send the logs","due_text":"by tomorrow","source_span":"Will do, by tomorrow","confidence":0.85}]}
Lena->Group: "I'll try tonight, no promises" -> {"promises":[]}
Sam->Priya: "Can you confirm the URL?" -> {"promises":[]}
Omar->Group: "Someone needs to book the hall." -> {"promises":[]}
Kim->Group: "Oh sure, I'll rebuild the whole platform by lunch 🙄" -> {"promises":[]}
Ana->Raj: "Slipped, I'll send it Monday instead of Friday." -> {"promises":[]}"""

LINK_SYSTEM = """Decide if a NEW message resolves one OPEN promise:
done = maker says/shows (attachment, link, "sent", "ho gaya") they finished it;
cancelled = no longer needed or withdrawn; rescheduled = deadline moved (give new_due_text);
none = question, request, "not yet", "almost done", unrelated, or ambiguous across candidates.
Pick at most one. Return JSON: {"target_id": "<id or null>", "status": "done|cancelled|rescheduled|none", "new_due_text": "<words or null>"}"""

LINK_SCHEMA = {"type": "object", "required": ["target_id", "status"], "properties": {
    "target_id": {"type": ["string", "null"]}, "status": {"type": "string"}, "new_due_text": {"type": ["string", "null"]}}}


def extract_user_prompt(msg: Message, context: Sequence[Message]) -> str:
    ctx = "\n".join(f"[{c.sender} -> {c.recipient}] {c.text}" for c in context) or "(none)"
    att = f"\nAttachments: {', '.join(msg.attachments)}" if msg.attachments else ""
    subj = f"\nSubject: {msg.subject}" if msg.subject else ""
    return (f"Source: {msg.source} ({msg.ts:%A}).{subj}\n"
            f"Context:\n{ctx}\n\nMessage from {msg.sender} to {msg.recipient}:{att}\n\"\"\"{msg.text}\"\"\"")


def link_user_prompt(msg: Message, candidates: list) -> str:
    lines = "\n".join(f'- id={t.promise_id} | {t.owner} -> {t.counterparty} | action: {t.action} | said: "{t.span}" | due: {t.due}' for t in candidates)
    att = f"\nAttachments: {', '.join(msg.attachments)}" if msg.attachments else ""
    subj = f"\nSubject: {msg.subject}" if msg.subject else ""
    return (f"Open promises:\n{lines}\n\nNew message ({msg.source}, {msg.ts:%Y-%m-%d %H:%M}, {msg.ts:%A}) from {msg.sender} to {msg.recipient}:{subj}{att}\n"
            f"\"\"\"{msg.text}\"\"\"")
