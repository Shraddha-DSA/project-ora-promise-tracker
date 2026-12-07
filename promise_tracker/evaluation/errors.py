"""Group mistakes into named types with 3 real examples each (generated from the actual predictions)."""
from __future__ import annotations
from collections import defaultdict

NEXT = {
    "FP: hedge": "Add an explicit commitment-strength label (firm / hedged / none) and train or prompt on it; penalise hedge words with a calibrated classifier.",
    "FP: unowned": "Require a resolvable owner: reject when the subject is 'someone / we / koi' and no one accepts in the next 2 turns.",
    "FP: sarcasm": "Few-shot sarcasm examples plus an emoji/intensifier feature; send low-confidence items to a stronger model only (cascade).",
    "FP: third_party": "Separate 'speaker commits' from 'speaker reports someone else's plan'; owner must be the speaker or an explicit proxy statement.",
    "FP: reschedule/cancel message read as a new promise": "Run closing before extraction on every message (already done in the pipeline) and suppress; train extractor with these as negatives.",
    "FP: request/question/other": "Add more hard negatives; check whether the model is over-triggering on modal verbs.",
    "FP: closing-style or status message": "Distinguish completion reports from commitments; negatives from real completion messages.",
    "FP/FN: span boundary": "Score span overlap separately from detection; train a span-trimming step or prompt for 'shortest clause that carries the commitment'.",
    "FN: context-dependent promise (answers a request)": "Give the model the previous 3 turns (done) and the replied-to message; add a coreference step for 'will do / bhej dunga'.",
    "FN: Hinglish phrasing": "Add Hinglish few-shots and a Hinglish verb lexicon (deta hun, karwa dungi, rakhunga); fine-tune the 3B model on romanised Hindi.",
    "FN: multiple promises in one message": "Ask for one record per verb phrase and split on 'and I'll'; evaluate multi-promise recall separately.",
    "FN: proxy / collective / event-trigger / elliptical": "Policy decisions need annotator agreement first; then add rule features or examples per sub-type.",
    "FN: other": "Inspect individually; probably annotation or prompt issues.",
    "DUE: wrong or missing deadline": "Keep the model out of calendar arithmetic (done: it returns the phrase); resolve context deadlines from the replied-to message; extend the parser (ordinal dates, 'EOW', 'agle hafte').",
    "ACTION: wording differs from gold": "Action wording is subjective; evaluate with an embedding or LLM judge instead of token F1.",
    "CLOSE FN: upstream_promise_missed": "Closing cannot recover a promise extraction never found: fix extraction recall first; consider linking from the evidence side (propose a promise from the evidence).",
    "CLOSE FN: no_completion_cue": "Add attachment / link-only evidence and implicit-completion cues; use an LLM on every candidate-bearing message instead of cue gating.",
    "CLOSE FN: abstained_or_no_candidate": "Embedding retrieval over open promises (multilingual MiniLM) before the verifier; relax the lexical requirement for same-thread replies.",
    "CLOSE FN/FP: wrong_target": "Cross-encoder / LLM verifier that sees all candidates at once; use reply-to and attachment names more strongly; penalise already-closed promises.",
    "CLOSE FN/FP: wrong_status": "Separate status classifier (done / cancel / move) from the linker.",
    "CLOSE FP: closure_on_message_without_gold_closure": "Stricter completion detector (negation, questions, plans) and a minimum lexical overlap even for attachments.",
}
NEG_PRIORITY = [("hedge", "FP: hedge"), ("unowned", "FP: unowned"), ("sarcasm", "FP: sarcasm"),
                ("third_party_plan", "FP: third_party"), ("third_party_prediction", "FP: third_party"),
                ("reschedule", "FP: reschedule/cancel message read as a new promise"), ("cancel_msg", "FP: reschedule/cancel message read as a new promise"),
                ("self_cancel", "FP: reschedule/cancel message read as a new promise"),
                ("request", "FP: request/question/other"), ("closing_neg", "FP: closing-style or status message"), ("not_a_commitment", "FP: request/question/other")]


def _fn_type(g):
    t = set(g["tags"])
    if t & {"context_action", "context_due"}: return "FN: context-dependent promise (answers a request)"
    if "hinglish" in t or "code_mixed" in t: return "FN: Hinglish phrasing"
    if "multi_promise" in t: return "FN: multiple promises in one message"
    if t & {"proxy", "collective_we", "event_trigger", "elliptical", "dropped_subject"}: return "FN: proxy / collective / event-trigger / elliptical"
    return "FN: other"


def _fmt(x, key):
    return x if isinstance(x, str) else (x or {}).get(key)


def group_errors(ds, sr) -> dict:
    g = defaultdict(list)
    det = sr.extraction["details"]
    fp_msgs = {d["message_id"] for d in det["fp"]}
    fn_msgs = {d["message_id"] for d in det["fn"]}
    for d in det["fp"]:
        mid, m = d["message_id"], ds.by_id[d["message_id"]]
        if mid in fn_msgs:
            g["FP/FN: span boundary"].append((m.text, f"gold span: {_gold_spans(ds, mid)} | predicted span: {d['pred']['source_span']!r}"))
            continue
        tags = ds.negative_tags.get(mid, set())
        label = next((lab for tag, lab in NEG_PRIORITY if tag in tags), "FP: request/question/other")
        g[label].append((m.text, f"predicted promise: {d['pred']['source_span']!r} (tags: {sorted(tags) or 'none'})"))
    for d in det["fn"]:
        mid, m = d["message_id"], ds.by_id[d["message_id"]]
        if mid in fp_msgs:
            continue                                            # already reported as span boundary
        g[_fn_type(d["gold"])].append((m.text, f"missed gold promise: {d['gold']['source_span']!r} (owner {d['gold']['owner']}, tags {d['gold']['tags']})"))
    for d in det["tp"]:
        gd, pd = d["gold"], d["pred"]
        m = ds.by_id[d["message_id"]]
        from ..dates import same_instant
        from .metrics import token_f1
        if not same_instant(gd["due"], pd.get("due")):
            g["DUE: wrong or missing deadline"].append((m.text, f"gold due {gd['due']} ({gd['due_text']!r}) | predicted {pd.get('due')}"))
        if token_f1(gd["action"], pd.get("action") or "") < 0.5:
            g["ACTION: wording differs from gold"].append((m.text, f"gold action {gd['action']!r} | predicted {pd.get('action')!r}"))
    for key in ("rule_e2e", "llm_e2e"):
        c = sr.closing.get(key)
        if not c:
            continue
        pre = "" if key == "rule_e2e" else "[LLM linker] "
        for x in c["fn"]:
            why = x["reason"]
            lab = {"upstream_promise_missed": "CLOSE FN: upstream_promise_missed", "no_completion_cue": "CLOSE FN: no_completion_cue",
                   "abstained_or_no_candidate": "CLOSE FN: abstained_or_no_candidate", "wrong_target": "CLOSE FN/FP: wrong_target",
                   "wrong_status": "CLOSE FN/FP: wrong_status"}[why]
            g[lab].append((x["text"], f"{pre}expected {x['closure']['status']} -> {x['closure']['target_promise_id']}"))
        for x in c["fp"]:
            lab = "CLOSE FP: closure_on_message_without_gold_closure" if x["reason"].startswith("closure_on") else "CLOSE FN/FP: wrong_target"
            g[lab].append((x["text"], f"{pre}predicted {x['pair'][2]} -> {x['pair'][0]}"))
    return g


def _gold_spans(ds, mid):
    return [p["source_span"] for p in ds.gold_by_msg.get(mid, [])]


def render(ds, results: list, examples: int = 3) -> str:
    out = ["# Error analysis (generated by run_evaluation.py from the actual predictions)\n"]
    for sr in results:
        if sr.skipped:
            out.append(f"## {sr.name}\nSKIPPED: {sr.skipped}\n")
            continue
        out.append(f"## {sr.name}\n")
        groups = group_errors(ds, sr)
        out.append("| Error type | Count |\n|---|---:|")
        for k, v in sorted(groups.items(), key=lambda kv: -len(kv[1])):
            out.append(f"| {k} | {len(v)} |")
        out.append("")
        for k, v in sorted(groups.items(), key=lambda kv: -len(kv[1])):
            out.append(f"### {k} ({len(v)})")
            for text, detail in v[:examples]:
                out.append(f"- `{text[:140]}`  \n  {detail}")
            out.append(f"- **Next:** {NEXT.get(k, '')}\n")
    return "\n".join(out)
