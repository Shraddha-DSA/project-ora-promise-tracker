# 5-minute walkthrough (suggested script)
0:00 Problem + one-command run: `python run_evaluation.py` — show the table, point at SKIPPED rows and why (honesty).
0:45 Dataset: open `data/source/chats.txt`, show a Hinglish promise, a hedge, a sarcasm negative, a cross-source closure (WhatsApp promise → email evidence); show `annotation_guide.md` decisions table.
1:45 Extraction: `extractors/` interface; LLM returns the deadline *phrase*, `dates.py` resolves it (live: "kal subah tak", "next Monday", "in 2 hours"). Show span repair.
2:45 Closing: `pipeline.py` order (closing before extraction), ledger states, linker abstaining on ambiguity, cross-source example.
3:30 Measurement: strict vs relaxed, oracle vs end-to-end, CI, cost from tokens; what the original did wrong (oracle ids) — be explicit.
4:15 Known gaps (README list) and the 4-week plan. Offer the live change: e.g. add a deadline phrase to `dates.py` + a test.
