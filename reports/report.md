# Finding and closing promises — report

## Approach
**Data.** 160 unique synthetic messages (102 WhatsApp incl. group + 1:1 + Hinglish, 23 email, 35-utterance / 7-minute call), 47 gold promises, 43 closure events
(34 done, 6 cancelled, 3 rescheduled; 10 cross-source, e.g. WhatsApp promise → email evidence, call → WhatsApp). Hard cases are tagged: hedges (8), "someone should" (4), sarcasm (3),
third-party plans, proxy promises, multi-promise messages, requests, cancel/reschedule messages. Rules are in `data/annotation_guide.md`; labels are validated at build time. **One annotator; no agreement measured.**
**Extraction.** One interface, three implementations: regex baseline, small local LLM (Qwen2.5-3B via Ollama, CPU), hosted LLM (Gemini). LLMs get the previous 3 messages of the thread, return JSON with the *deadline phrase*;
a deterministic resolver turns "kal subah tak / by EOD / next Monday / in 2 hours" into timestamps from the message time (models are poor at calendar arithmetic). Output is validated: spans are repaired or dropped, owners snapped to participants.
**Closing.** A ledger (open → done | cancelled; rescheduled stays open) indexed by person and thread. Each new message is checked *before* extraction; a rule linker scores candidates by IDF-weighted overlap of action words with message text, subject and attachment names, plus thread/reply-to; it abstains when two promises fit.
An LLM verifier (same interface) re-ranks the shortlist. Source type is never used, so cross-app closing is the same code path.
**Measurement.** Relaxed event F1 (span IoU ≥ 0.5 + owner) with bootstrap 95% CI, strict exact-span F1, field accuracy, closing exact (promise, evidence, status) — end-to-end (no gold ids) and with oracle promises — median/p95 latency, tokens, cost per 1,000 messages from real token counts.

## Results (this repo, measured on a 1-CPU sandbox)
| System | Extract P / R / F1 [95% CI] | Close P / R / F1 (e2e) | Close F1, oracle promises | Median ms/msg | $ / 1,000 msgs |
|---|---|---|---|---|---|
| Regex baseline (dev-fit) | 0.851 / 0.851 / 0.851 [0.75–0.92] | 0.943 / 0.767 / 0.846 | 0.988 | 0.0 | $0 |
| Qwen2.5-3B, CPU (Ollama) | **not run — no model/network in the build sandbox** | not run | not run | not run | API $0; electricity via `--local-watts` |
| Gemini (hosted) | **not run — no key/network in the build sandbox** | not run | not run | not run | needs `--price-in/--price-out` |

Strict F1 of the baseline 0.830; owner accuracy 1.00, counterparty 0.90, action token-F1 0.65, due exact 0.95. `python run_evaluation.py --systems rules,ollama,gemini` fills the two empty rows and regenerates everything here.
**The baseline was written while looking at this data, so 0.85 / 0.99 are upper-ish bounds, not evidence of generalisation**; with 47 promises a ±0.09 interval is normal. The LLM code path is verified only against a local mock server.
Other measured numbers: the cue gate sends 76/160 messages to a model and keeps 45/45 gold-promise messages (≈ halves model cost on this mix); redacting attachment names (privacy step) lowers oracle closing F1 0.988 → 0.951; closing throughput is flat at ~27–30k msg/s to 48k messages vs 21k → 2.4k msg/s (160 → 1,600) for the original design.

## Error analysis (baseline, generated from real predictions in `reports/error_analysis.md`)
1. **Sarcasm read as a promise (2)** — "Sure, I'll finish the entire billing migration before lunch. Totally realistic." · "Oh sure, I'll rewrite the whole app by tonight, easy." Next: sarcasm few-shots/classifier; route low-confidence items to the stronger model.
2. **Reschedule / cancel read as a new promise (2)** — "Rate limit fix is slipping, I'll finish it Friday instead of tomorrow." · "I'll send the draft tomorrow—actually, no, cancel that." Next: more such negatives; the pipeline already suppresses them in the ledger.
3. **Span boundaries (3)** — "Asha, rate limit wala bug mere paas hai, main parso tak close kar dunga." (whole sentence instead of the clause) · "Ready rakhunga, tension mat lo." · "Rohan will send…, I'll make sure of it." Next: score spans by overlap (done) and prompt for the shortest committing clause.
4. **Context-dependent / elliptical promises (3)** — "Sure, will do." (missed) · "Haan haan, bhej dunga." (found, but deadline lives in the previous message → due missing) · "Fine, logging fix kal tak." (no verb, missed). Next: give the replied-to message, inherit action/deadline from the request.
5. **Closing abstains (5)** — "Here you go." (attachment only) · "done bro" · "Rohan's listing copy is in the store console now." Next: embedding retrieval over open promises + LLM verifier; treat attachment/link-only messages as evidence candidates.
6. **Closing wrong target after weak extraction (4)** — "Screenshots bhej diye." linked to the wrong open promise when the extractor's action text was noisy. Next: link from the evidence side; use the verifier.
Also seen in tests: two promises about the same bug (dark-mode fix vs screenshots) make "deadline moved to Monday" genuinely ambiguous — the linker abstains.

## What I would build in 4 more weeks
**W1** second annotator + adjudication, 3× more data with real-world noise (voice-note transcripts, forwarded mails, code-switching in Devanagari), kappa on spans/closures, held-out test split frozen.
**W2** fine-tune/LoRA the 3B model on Hinglish + hard negatives; schema-constrained decoding; confidence calibration and cascade (small model first, hosted only when unsure) using the gate.
**W3** replace lexical retrieval with a multilingual embedding index + cross-encoder verifier; multi-closure messages; promise-from-evidence proposals; persistent, encrypted ledger (sqlite/SQLCipher) with an audit trail.
**W4** latency/memory/energy profiling on target laptops, privacy review (on-device default, redaction of names with reversible tokens), a small review UI for human confirmation of low-confidence links, and a recorded walkthrough.
