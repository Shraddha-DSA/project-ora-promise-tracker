"""Compile data/source/chats.txt into the JSONL files used by the evaluation.

    python data/build_dataset.py            # rebuild + validate
    python data/build_dataset.py --check    # validate only (fails if jsonl is stale)

The authoring format keeps gold labels next to the text they describe, so a reviewer can audit
a label without cross-referencing ids. Promise ids (P001...) are assigned in time order.
"""
import json, re, sys
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
TZ = "+05:30"


def kv(parts):
    out = {}
    for p in parts:
        k, _, v = p.partition("=")
        out[k.strip()] = v.strip()
    return out


def parse(src):
    msgs, promises, closures, negs = [], [], [], []
    thread, meta = None, {}
    cur = None
    for ln, raw in enumerate(src.splitlines(), 1):
        if not raw.strip() or raw.startswith("#"):
            continue
        if raw.startswith("THREAD "):
            parts = [x.strip() for x in raw[7:].split(" | ")]
            thread, meta = parts[0], kv(parts[1:])
            continue
        if raw.startswith("M "):
            mid, when, who, text = [x.strip() for x in raw[2:].split(" | ", 3)]
            sender, recipient = [x.strip() for x in who.split(">")]
            if when.startswith("+"):
                off = int(when[1:])
                ts = datetime.strptime(meta["start"], "%Y-%m-%d %H:%M") + timedelta(seconds=off)
            else:
                off, ts = None, datetime.strptime(when, "%Y-%m-%d %H:%M")
            cur = {"message_id": mid, "source": meta["source"], "thread_id": thread, "sender": sender,
                   "recipient": recipient, "timestamp": ts.strftime("%Y-%m-%dT%H:%M:%S") + TZ, "text": text,
                   "subject": None, "attachments": [], "reply_to": None, "offset_s": off}
            msgs.append(cur)
            continue
        line = raw.strip()
        code, rest = line[0], line[2:] if len(line) > 2 else ""
        parts = [x.strip() for x in rest.split(" | ")]
        if code == "R":
            f = kv(parts)
            cur["subject"] = f.get("subject") or None
            cur["attachments"] = [a for a in f.get("att", "").split(",") if a]
            cur["reply_to"] = f.get("reply") or None
        elif code == "P":
            label, f = parts[0], kv(parts[1:])
            promises.append({"label": label, "message_id": cur["message_id"], "owner": f["owner"], "counterparty": f["to"],
                             "action": f["action"], "due": (f["due"] + ":00" + TZ) if f.get("due") else None,
                             "due_text": f.get("due_text") or None, "source_span": f["span"],
                             "tags": [t for t in f.get("tags", "").split(",") if t]})
        elif code == "N":
            negs.append({"message_id": cur["message_id"], "tags": [t for t in kv(parts)["tags"].split(",") if t]})
        elif code == "C":
            f = kv(parts[1:])
            closures.append({"message_id": cur["message_id"], "status": parts[0], "target_label": f["target"],
                             "source_span": f["span"], "new_due": (f["new_due"] + ":00" + TZ) if f.get("new_due") else None})
        else:
            raise SystemExit(f"line {ln}: unknown annotation {raw!r}")
    return msgs, promises, closures, negs


def build(src):
    msgs, promises, closures, negs = parse(src)
    msgs.sort(key=lambda m: (m["timestamp"], m["message_id"]))
    ts = {m["message_id"]: m["timestamp"] for m in msgs}
    promises.sort(key=lambda p: (ts[p["message_id"]], p["source_span"]))
    pid = {p["label"]: f"P{i:03d}" for i, p in enumerate(promises, 1)}
    for p in promises:
        p["promise_id"] = pid[p["label"]]
    closures.sort(key=lambda c: (ts[c["message_id"]], c["source_span"]))
    for i, c in enumerate(closures, 1):
        c["closure_id"] = f"C{i:03d}"
        c["target_promise_id"] = pid[c.pop("target_label")]
    final = {}
    for c in closures:  # last event wins; rescheduled keeps the promise alive
        final[c["target_promise_id"]] = c["status"]
    for p in promises:
        p["status"] = {"done": "done", "cancelled": "cancelled", "rescheduled": "open"}.get(final.get(p["promise_id"]), "open")
        p["reschedules"] = sum(1 for c in closures if c["target_promise_id"] == p["promise_id"] and c["status"] == "rescheduled")
        del p["label"]
    return msgs, promises, closures, negs


def validate(msgs, promises, closures, negs):
    errs = []
    by = {m["message_id"]: m for m in msgs}
    if len(by) != len(msgs):
        errs.append("duplicate message ids")
    texts = [m["text"] for m in msgs]
    if len(set(texts)) != len(texts):
        dup = {t for t in texts if texts.count(t) > 1}
        errs.append(f"duplicate message texts: {sorted(dup)[:3]}")
    pby = {p["promise_id"]: p for p in promises}
    for p in promises:
        m = by[p["message_id"]]
        if p["source_span"] not in m["text"]:
            errs.append(f"{p['promise_id']}: span not in text")
        if p["due_text"] and p["due_text"] not in m["text"] and "context_due" not in p["tags"]:
            errs.append(f"{p['promise_id']}: due_text not in text")
        if p["owner"] not in (m["sender"],) and "proxy" not in p["tags"]:
            errs.append(f"{p['promise_id']}: owner != sender")
    for c in closures:
        m, p = by[c["message_id"]], pby[c["target_promise_id"]]
        if c["source_span"] not in m["text"]:
            errs.append(f"{c['closure_id']}: span not in text")
        if m["timestamp"] <= by[p["message_id"]]["timestamp"]:
            errs.append(f"{c['closure_id']}: evidence not after promise")
        if c["status"] == "rescheduled" and not c["new_due"]:
            errs.append(f"{c['closure_id']}: reschedule without new_due")
    for n in negs:
        if any(p["message_id"] == n["message_id"] for p in promises) and not {"multi", "reschedule"} & set(n["tags"]):
            pass
    call = [m for m in msgs if m["source"] == "call"]
    dur = max(m["offset_s"] for m in call) if call else 0
    if dur < 300:
        errs.append(f"call shorter than 5 min ({dur}s)")
    if len(msgs) < 150:
        errs.append("fewer than 150 messages")
    return errs


def stats(msgs, promises, closures, negs):
    from collections import Counter
    hin = {p["message_id"] for p in promises if {"hinglish", "code_mixed"} & set(p["tags"])}
    hin |= {n["message_id"] for n in negs if "hinglish" in n["tags"]}
    call = [m for m in msgs if m["source"] == "call"]
    return {"message_count": len(msgs), "promise_count": len(promises), "closure_event_count": len(closures),
            "sources": dict(Counter(m["source"] for m in msgs)),
            "threads": len({m["thread_id"] for m in msgs}),
            "call_utterances": len(call), "call_span_seconds": max(m["offset_s"] for m in call),
            "closure_status": dict(Counter(c["status"] for c in closures)),
            "cross_source_closures": sum(1 for c in closures if next(m for m in msgs if m["message_id"] == c["message_id"])["source"]
                                         != next(m for m in msgs if m["message_id"] == next(p for p in promises if p["promise_id"] == c["target_promise_id"])["message_id"])["source"]),
            "promise_tag_counts": dict(Counter(t for p in promises for t in p["tags"])),
            "negative_tag_counts": dict(Counter(t for n in negs for t in n["tags"])),
            "hinglish_message_count": len(hin), "synthetic": True}


def dump(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def main():
    msgs, promises, closures, negs = build((HERE / "source" / "chats.txt").read_text(encoding="utf-8"))
    errs = validate(msgs, promises, closures, negs)
    if errs:
        sys.exit("DATASET INVALID:\n  " + "\n  ".join(errs))
    out = {"messages.jsonl": msgs, "gold_promises.jsonl": promises, "gold_closures.jsonl": closures, "gold_negatives.jsonl": negs}
    if "--check" in sys.argv:
        for name, rows in out.items():
            cur = (HERE / name).read_text(encoding="utf-8")
            if cur != "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows):
                sys.exit(f"{name} is stale; run python data/build_dataset.py")
        print("dataset OK")
        return
    for name, rows in out.items():
        dump(HERE / name, rows)
    (HERE / "manifest.json").write_text(json.dumps(stats(msgs, promises, closures, negs), indent=2), encoding="utf-8")
    print(json.dumps(stats(msgs, promises, closures, negs), indent=2))


if __name__ == "__main__":
    main()
