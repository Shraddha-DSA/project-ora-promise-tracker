# Labelling guide v2 (one page)

**Unit.** One message = one WhatsApp post, one email body, or one call-transcript utterance (with its time offset).
**Time zone.** Asia/Kolkata. All gold `due` values are full ISO timestamps, resolved against the *message* time.

## What to label
A **promise** is a first-person commitment by a specific person to do a specific thing for someone. One record per distinct commitment.
Record: `owner` (who must act), `counterparty` (who it is for: person, group, or `Meeting`), `action` (short imperative phrase),
`due` (ISO or null), `due_text` (the exact words giving the deadline, empty if none), `source_span` (exact contiguous words that carry the commitment — copy, never paraphrase).
Spans start at the commitment ("I'll...", "main...") and drop leading fillers ("Okay,", "Haan,"). Keep the deadline inside the span when it is in the same clause.

## Decisions for hard cases (and their tag)
| Case | Label |
|---|---|
| "I'll try", "if I get time", "might", "koshish karunga", "can't promise" (`hedge`) | **Not a promise** |
| "someone should", "we should", "can someone…?" (`unowned`) | **Not a promise** — unless someone then accepts ("I'll take it"), which *is* (`resolves_unowned`) |
| Sarcasm / jokes: "in my dreams", "…, easy 🙄" (`sarcasm`) | **Not a promise** |
| "Rohan will send X" (speaker reports a third party's plan) (`third_party_plan`) | **Not a promise** |
| "Rohan will send X tomorrow, *I'll make sure of it*" (`proxy`) | **Promise, owner = speaker**, action = "ensure Rohan sends X" |
| "I'll ask Rohan to deploy it" | Promise to *ask*, not to deploy |
| "We'll circulate the minutes" (`collective_we`) | Promise, owner = speaker (accountable) |
| Answers a request: "Sure, will do" / "Haan, bhej dunga" (`context_action`, `context_due`) | Promise; action and a deadline stated in the request are inherited from the replied-to message |
| Event trigger: "once CI passes", "after the call" (`event_trigger`) | Promise, `due = null` (no calendar date is stated) |
| Two commitments in one sentence (`multi_promise`) | Two records, two spans |
| Requests, questions, status reports, past actions | Not promises |
| "I'll send it tomorrow — actually, cancel that" (`self_cancel`) | Net **no** promise |

## Deadline conventions (the parser implements exactly these)
date only (tomorrow, kal, Friday, 4 Dec, today) → that day **23:59** · EOD / end of day → **18:00** · morning/subah **12:00**, afternoon **15:00**, evening/shaam **18:00**, noon 12:00, tonight/raat **23:59** ·
a weekday name (incl. "next Monday") → the **first such weekday strictly after the message date** · "by 5"/"4 baje" → 1–7 read as pm, 8–11 as am · "in N minutes/hours" → exact offset ·
"within N business days" → N weekdays later, 23:59 · event-relative → null. *Never infer a date that was not stated.*

## Closure events (separate from promises)
`done` — the promise-maker says or shows it is kept ("sent!", "done bro", "call ho gaya", an attachment, a link). The **earliest** such message is the evidence; later acknowledgements ("thanks, received") are not labelled.
Evidence counts only if it can be tied to one specific open promise; a bare "done" that fits several is **not** labelled.
`cancelled` — the promise is withdrawn or no longer needed, by the owner *or* the counterparty. `rescheduled` — the deadline moves (record `new_due`); the promise stays open and may still be closed later.
A cancel / reschedule message is **not** a new promise (`reschedule`, `cancel_msg` negatives). Cross-source links are expected (WhatsApp → email, call → WhatsApp); source type never matters.
History is never deleted: the promise record stays, closures are added.

## Consistency checks (enforced by `python data/build_dataset.py`)
Every span is an exact substring; `due_text` occurs in the message (except `context_due`); closure evidence is later than its promise; message texts are unique (no padding); the call spans ≥ 5 minutes.
**Known limit:** one annotator (the author). No inter-annotator agreement has been measured — see README "Known gaps".
