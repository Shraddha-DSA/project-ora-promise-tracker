# Promise tracker — find promises in messy chats and notice when they are kept

Reads WhatsApp-style chats (with Hinglish), email threads and a call transcript; outputs every promise
(`owner, counterparty, action, due, source_span, confidence`) and links later messages that **close, cancel or reschedule** them — including across apps.

```bash
python run_evaluation.py          # one command: results table + reports/{results.md,results.json,error_analysis.md}
python -m unittest discover -s tests -t .      # 70 tests, no dependencies          (also: make eval / make test)
```
No dependencies (Python 3.10+ standard library). Models that cannot run are printed as **SKIPPED + reason**, never scored as zero.

## Run the real model comparison (needs your machine)
Copy `.env.example` to `.env`, then paste your Gemini API key into `GEMINI_API_KEY` (optional if testing Ollama only).
The runner reads `.env` automatically and does not override environment variables already set in your shell.

Windows PowerShell:
```powershell
ollama pull qwen2.5:1.5b
py run_evaluation.py --systems rules,ollama --ollama-model qwen2.5:1.5b
# After adding a valid key to .env:
py run_evaluation.py --systems rules,ollama,gemini --ollama-model qwen2.5:1.5b
```

macOS/Linux:
```bash
ollama pull qwen2.5:1.5b
python run_evaluation.py --systems rules,ollama,gemini --ollama-model qwen2.5:1.5b
```
Options: `--gate` (skip model calls on messages with no commitment cue), `--redact` (mask emails/phones/URLs/attachment names before text leaves the machine),
`--workers N`, `--ollama-model qwen2.5:1.5b` (Qwen2.5-3B is ~3.1B parameters including embeddings; use 1.5B or `gemma2:2b` if "≤3B" must be strict), `--no-llm-closing`.
**Prices are not guessed:** until you pass `--price-in/--price-out` (or fill `config/pricing.json` from the provider's current sheet) the cost column shows `n/a` and says why.
Run the local model CPU-only (e.g. `CUDA_VISIBLE_DEVICES=` / Ollama with no GPU) and note the CPU/RAM printed in the table header.

## Design
```
data/source/chats.txt  -> build_dataset.py -> messages / gold_promises / gold_closures / gold_negatives (.jsonl)  (labels live next to the text)
promise_tracker/
  dates.py                 relative dates (kal, parso, by EOD, next Monday, in 2 hours, 4 baje, 3 business days) — deterministic, models only return the phrase
  extractors/              one interface: Extractor.extract(msg, context) -> ExtractResult   [rules | LLMExtractor(backend) | Replay]
  llm/                     Ollama + Gemini backends (retries, token counts), sqlite response cache, prompts (few-shots independent of the eval data)
  closing/                 Ledger (state machine, indexed by person/thread) + RuleLinker + LLMLinker (same interface)
  pipeline.py              Tracker.process(msg): closing is resolved BEFORE extraction; cancel/reschedule messages are not new promises
  gate.py / privacy.py     optional cost cut / redaction layers that wrap any extractor
  evaluation/              matching, metrics (strict+relaxed, field accuracy, per-tag, bootstrap CI), costs, runner, error-analysis generator
```
**Scalability.** Candidate lookup is by person/thread index, so per-message closing cost does not grow with history (`make scale`: the original
O(promises × messages) linker falls from 21k to 2.4k msg/s between 160 and 1,600 messages; this one stays ~27–30k msg/s up to 48,000 messages — closing stage only, regex extractor).
Model calls are the real bottleneck: they are parallel (`--workers`), cached (sqlite, keyed by prompt+model), and optionally gated. In-memory ledger today; persistence is a known gap.

## What was wrong with the first version (fixed here)
1. **Closing was scored with an oracle**: predicted promises were given their *gold* id before linking. Now they map to gold only by span overlap (test `TestNoGoldLeakage`).
2. **Padded, templated data**: 25 duplicate "filler" messages, a "6-minute call" of 10 lines with hard-coded duration, closing messages that pasted the action text, wrong gold targets. Rebuilt: 160 unique messages, a 35-utterance 7-minute call, natural closing messages (attachment-only, "done bro", Hinglish), validated on build.
3. Prompt bug (literal `\n`), no token accounting, cost never computed, `due`/`action`/`counterparty` never scored, no retries/validation/cache, tests needed uninstalled `pytest`.
4. Found by the new tests: "signed" counted as completion; "almost done" counted as done; sarcasm cut by the sentence splitter; a reminder that "standup moved" rescheduled an unrelated promise.

## Known gaps (read before trusting any number)
- **No model has been run in this repo's CI.** The LLM path is tested against a local mock Ollama/Gemini server (request shapes, retries, token counts, cache, failure handling); real API shapes/model behaviour are unverified until you run it once.
- **Synthetic data, one annotator, no inter-annotator agreement.** 160 messages / 47 promises gives wide intervals (the rules F1 CI is ±0.09). Never real chats.
- **The regex baseline and the rule linker were developed while looking at this data** (dev-fit, no held-out split). Their scores — especially closing with oracle promises (0.988) — are optimistic. The LLMs use independent few-shots, but the prompt was also written by the same author.
- Closing: lexical/IDF + heuristics, no embeddings; one closure per message; a message that closes two promises is not handled; the LLM linker is only called when a cue regex fires (cue recall bounds it).
- Dates: IST only; conventions are documented choices (EOD=18:00, "next Monday" = first Monday after today); no DST, no Hindi script, no ordinal-week phrases.
- Latency of the local model depends entirely on the machine; the sandbox this was built in had 1 CPU and no model.
- Ledger is in memory; no auth/encryption/persistence; hosted-model privacy = `--redact` (masks contact details, cannot mask names, which the task needs).
- Call transcript is synthetic text with offsets, not ASR output (no disfluencies, overlaps, speaker errors).

## Credits
Standard library only. Ideas: IDF-weighted lexical matching; bootstrap CIs. AI assistance was used to write this code; every line is explainable on the follow-up call.
