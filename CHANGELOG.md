# Changes from the first submission
- Closing evaluation no longer uses gold ids (oracle leak) — reported separately as "oracle promises".
- New dataset (160 unique messages, real 7-minute/35-utterance call, 10 cross-source closures, hard negatives tagged), authored in a reviewable DSL and validated at build time; one-page labelling guide rewritten to match.
- Package restructure: one extractor interface (rules / Ollama / Gemini / replay), shared LLM output validation + span repair, ledger state machine, LLM closing verifier.
- Metrics: strict + relaxed event F1, bootstrap CI, owner/counterparty/action/due accuracy, per-tag recall, false positives per hard-negative type, tokens, p95 latency, throughput, cost per 1,000 messages (from real token counts; prices never invented).
- Reproducibility/scale: sqlite response cache with original latency, parallel workers, retries, cue gate, redaction option, scale benchmark.
- 70 stdlib unit tests including a mock Ollama/Gemini HTTP server.
