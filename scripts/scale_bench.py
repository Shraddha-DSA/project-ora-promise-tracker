"""Throughput of the closing stage as the message stream grows.

Replicates the corpus N times with distinct people (so every copy is an independent team) and measures:
  * legacy   - the original submission's match_closures (every promise scans every message: O(P x M)), reproduced below
  * indexed  - this repo's Tracker (extractor + ledger indexed by person/thread + RuleLinker)
Reports messages/second. Rules extractor only: this isolates the pipeline, not model speed."""
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from promise_tracker.closing import RuleLinker                      # noqa: E402
from promise_tracker.dataio import read_jsonl, DATA                 # noqa: E402
from promise_tracker.extractors import RuleExtractor                # noqa: E402
from promise_tracker.pipeline import Tracker                        # noqa: E402
from promise_tracker.schema import Message                          # noqa: E402


def legacy_match_closures(messages, predictions):   # verbatim logic of src/closing.py in the original submission
    norm = lambda s: re.sub(r"[^a-z0-9 ]", " ", (s or "").lower()).strip()
    by_id = {m["message_id"]: m for m in messages}
    results = []
    for p in predictions:
        action = {x for x in set(norm(p.get("action")).split()) if len(x) > 3}
        cands = []
        for m in messages:
            if m["message_id"] == p["message_id"] or m["timestamp"] < by_id[p["message_id"]]["timestamp"]:
                continue
            txt = norm(m["text"])
            overlap = len(action & set(txt.split()))
            if overlap and any(x in txt for x in ("done", "sent", "attached", "complete", "finished", "ho gaya", "uploaded", "shared", "booked", "called")):
                cands.append((overlap, m))
        if cands:
            cands.sort(key=lambda x: (x[0], x[1]["timestamp"]), reverse=True)
            results.append(cands[0][1]["message_id"])
    return results


def replicate(raw, n):
    out = []
    for i in range(n):
        for d in raw:
            d = dict(d)
            d["message_id"] += f"@{i}"; d["thread_id"] += f"@{i}"
            d["sender"] += f"{i}"; d["recipient"] += f"{i}"
            d["reply_to"] = d["reply_to"] + f"@{i}" if d.get("reply_to") else None
            out.append(d)
    return sorted(out, key=lambda d: (d["timestamp"], d["message_id"]))


def bench_indexed(raw):
    msgs = [Message.from_dict(d) for d in raw]
    tr = Tracker(RuleExtractor(), RuleLinker())
    t = time.perf_counter()
    last = {}
    for m in msgs:
        tr.process(m, last.get(m.thread_id, []))
        last[m.thread_id] = (last.get(m.thread_id, []) + [m])[-3:]
    return time.perf_counter() - t, sum(1 for x in tr.ledger.items.values() if x.status == "done")


def bench_legacy(raw):
    ex = RuleExtractor(); preds = []
    for d in raw:
        for p in ex.extract(Message.from_dict(d)).promises:
            preds.append({**p, "message_id": d["message_id"]})
    t = time.perf_counter()
    legacy_match_closures(raw, preds)
    return time.perf_counter() - t


if __name__ == "__main__":
    base = read_jsonl(DATA / "messages.jsonl")
    sizes = [1, 5, 10, 50, 150, 300]
    legacy_cap = 10
    rows = ["| Messages | Legacy O(P x M) msg/s | Indexed pipeline msg/s | Indexed total s |", "|---:|---:|---:|---:|"]
    for n in sizes:
        raw = replicate(base, n)
        ti, _ = bench_indexed(raw)
        leg = f"{len(raw) / bench_legacy(raw):,.0f}" if n <= legacy_cap else "not run (quadratic)"
        rows.append(f"| {len(raw):,} | {leg} | {len(raw) / ti:,.0f} | {ti:.2f} |")
    print("\n".join(rows))
