from __future__ import annotations
import random
import re
from collections import defaultdict

from ..closing.linker import classify
from ..dates import same_instant
from ..extractors.base import ReplayExtractor, gold_as_predictions
from ..pipeline import Tracker
from .matching import match_message, norm_span


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"p": p, "r": r, "f1": 2 * p * r / (p + r) if p + r else 0.0, "tp": tp, "fp": fp, "fn": fn}


def _words(s: str) -> list:
    return [w for w in re.findall(r"[a-z0-9']+", (s or "").lower()) if w not in {"the", "a", "an", "to", "of", "for"}]


def token_f1(a: str, b: str) -> float:
    wa, wb = _words(a), _words(b)
    if not wa or not wb:
        return 0.0
    common = sum(min(wa.count(w), wb.count(w)) for w in set(wa))
    if not common:
        return 0.0
    p, r = common / len(wb), common / len(wa)
    return 2 * p * r / (p + r)


def evaluate_extraction(ds, preds: dict, bootstrap: int = 500, seed: int = 0) -> dict:
    per_msg = {}
    strict = relaxed = None
    s_tp = s_fp = s_fn = r_tp = r_fp = r_fn = 0
    details = {"tp": [], "fp": [], "fn": []}
    field_n = 0
    f_owner = f_cp = f_due = f_due_gold = f_due_gold_n = 0
    f_action = 0.0
    tag_hit, tag_tot = defaultdict(int), defaultdict(int)
    neg_fp, neg_tot = defaultdict(int), defaultdict(int)
    for m in ds.messages:
        gold = ds.gold_by_msg.get(m.id, [])
        pred = preds.get(m.id, [])
        gk = {(norm_span(g["source_span"]), g["owner"].lower()) for g in gold}
        pk = {(norm_span(p.get("source_span")), (p.get("owner") or "").lower()) for p in pred}
        s_tp_m, s_fp_m, s_fn_m = len(gk & pk), len(pk - gk), len(gk - pk)
        pairs = match_message(m.text, gold, pred, require_owner=True)
        tp_m = len(pairs)
        fp_m, fn_m = len(pred) - tp_m, len(gold) - tp_m
        per_msg[m.id] = (tp_m, fp_m, fn_m, s_tp_m, s_fp_m, s_fn_m)
        s_tp += s_tp_m; s_fp += s_fp_m; s_fn += s_fn_m; r_tp += tp_m; r_fp += fp_m; r_fn += fn_m
        mg = {gi for gi, _ in pairs}; mp = {pi for _, pi in pairs}
        for gi, pi in pairs:
            details["tp"].append({"message_id": m.id, "gold": gold[gi], "pred": pred[pi]})
        for gi, g in enumerate(gold):
            for t in g["tags"]:
                tag_tot[t] += 1
                tag_hit[t] += gi in mg
            if gi not in mg:
                details["fn"].append({"message_id": m.id, "gold": g, "pred": None})
        for pi, p in enumerate(pred):
            if pi not in mp:
                details["fp"].append({"message_id": m.id, "gold": None, "pred": p})
        for t in ds.negative_tags.get(m.id, ()):
            neg_tot[t] += 1
            neg_fp[t] += int(len(pred) > 0 and not gold)
        # field accuracy on span matches that do not require the owner to be right
        for gi, pi in match_message(m.text, gold, pred, require_owner=False):
            g, p = gold[gi], pred[pi]
            field_n += 1
            f_owner += (g["owner"].lower() == (p.get("owner") or "").lower())
            f_cp += (g["counterparty"].lower() == (p.get("counterparty") or "").lower())
            f_action += token_f1(g["action"], p.get("action") or "")
            ok = same_instant(g["due"], p.get("due"))
            f_due += ok
            if g["due"]:
                f_due_gold_n += 1; f_due_gold += ok
    # bootstrap CI over messages (relaxed F1)
    ids = list(per_msg)
    rng = random.Random(seed)
    f1s = []
    for _ in range(bootstrap):
        tp = fp = fn = 0
        for mid in (ids[rng.randrange(len(ids))] for _ in ids):
            a = per_msg[mid]; tp += a[0]; fp += a[1]; fn += a[2]
        f1s.append(prf(tp, fp, fn)["f1"])
    f1s.sort()
    ci = (f1s[int(0.025 * len(f1s))], f1s[int(0.975 * len(f1s)) - 1]) if f1s else (0.0, 0.0)
    return {"strict": prf(s_tp, s_fp, s_fn), "relaxed": prf(r_tp, r_fp, r_fn), "relaxed_f1_ci95": ci,
            "fields": {"n": field_n, "owner": f_owner / field_n if field_n else 0, "counterparty": f_cp / field_n if field_n else 0,
                       "action_token_f1": f_action / field_n if field_n else 0, "due_exact": f_due / field_n if field_n else 0,
                       "due_exact_when_gold_has_due": f_due_gold / f_due_gold_n if f_due_gold_n else 0},
            "recall_by_gold_tag": {t: (tag_hit[t], tag_tot[t]) for t in sorted(tag_tot)},
            "false_positive_rate_by_negative_tag": {t: (neg_fp[t], neg_tot[t]) for t in sorted(neg_tot)},
            "details": details}


def evaluate_closing(ds, preds: dict, linker, oracle: bool = False) -> dict:
    """Run the full tracker over the stream with `preds` as the promise source, then score closure events.
    A predicted promise is mapped to a gold promise only through span/owner matching on its own message
    (never through gold ids), so extraction mistakes correctly propagate into closing."""
    use = gold_as_predictions(ds.gold_promises) if oracle else preds
    tracker = Tracker(ReplayExtractor(use), linker)
    events, pid_map = [], {}
    for m, ctx in ds.with_context():
        step = tracker.process(m, ctx)
        gold = ds.gold_by_msg.get(m.id, [])
        full = use.get(m.id, [])
        events.extend(step.closures)
        # map every promise predicted on this message (even suppressed ones are not in the ledger, so ignore those)
        for gi, pi in match_message(m.text, gold, full, require_owner=False, threshold=0.01):   # identity of the promise, not span quality
            pid_map[f"{m.id}#{pi}"] = gold[gi]["promise_id"]
    pred_pairs = {(pid_map.get(e.promise_id, e.promise_id), e.message_id, e.status) for e in events}
    gold_pairs = {(c["target_promise_id"], c["message_id"], c["status"]) for c in ds.gold_closures}
    link_pred = {(a, b) for a, b, _ in pred_pairs}
    link_gold = {(a, b) for a, b, _ in gold_pairs}
    by_status = {}
    for st in ("done", "cancelled", "rescheduled"):
        g = {x for x in gold_pairs if x[2] == st}
        by_status[st] = (len(g & pred_pairs), len(g))
    gold_by_key = {(c["target_promise_id"], c["message_id"]): c for c in ds.gold_closures}
    due_ok = due_n = 0
    for e in events:
        k = (pid_map.get(e.promise_id, e.promise_id), e.message_id)
        if e.status == "rescheduled" and k in gold_by_key and gold_by_key[k]["status"] == "rescheduled":
            due_n += 1; due_ok += same_instant(gold_by_key[k]["new_due"], e.new_due)
    # error details
    matched_gold_pids = set(pid_map.values())
    ev_by_msg = {e.message_id: e for e in events}
    fn, fp = [], []
    for c in ds.gold_closures:
        key = (c["target_promise_id"], c["message_id"], c["status"])
        if key in pred_pairs:
            continue
        msg = ds.by_id[c["message_id"]]
        e = ev_by_msg.get(c["message_id"])
        if e is not None:
            pg = pid_map.get(e.promise_id, e.promise_id)
            why = "wrong_status" if pg == c["target_promise_id"] else "wrong_target"
        elif c["target_promise_id"] not in matched_gold_pids and not oracle:
            why = "upstream_promise_missed"
        elif classify(msg) is None:
            why = "no_completion_cue"
        else:
            why = "abstained_or_no_candidate"
        fn.append({"closure": c, "reason": why, "text": msg.text})
    gold_msgs = {c["message_id"] for c in ds.gold_closures}
    for k in sorted(pred_pairs - gold_pairs):
        msg = ds.by_id[k[1]]
        fp.append({"pair": k, "reason": "closure_on_message_without_gold_closure" if k[1] not in gold_msgs else "wrong_target_or_status",
                   "text": msg.text})
    m_ = prf(len(pred_pairs & gold_pairs), len(pred_pairs - gold_pairs), len(gold_pairs - pred_pairs))
    return {"pairs": m_, "link_only": prf(len(link_pred & link_gold), len(link_pred - link_gold), len(link_gold - link_pred)),
            "recall_by_status": by_status, "new_due_accuracy": (due_ok, due_n), "fn": fn, "fp": fp,
            "ledger_open_at_end": sum(1 for t in tracker.ledger.items.values() if t.status == "open")}
