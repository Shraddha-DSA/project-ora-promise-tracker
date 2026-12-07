from __future__ import annotations
import os
import platform
import sys

from ..gate import Gate
from .costs import cost_per_1000


def hardware() -> dict:
    ram = None
    try:
        ram = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30, 1)
    except (ValueError, OSError, AttributeError):
        pass
    return {"platform": platform.platform(), "cpu_count": os.cpu_count(), "processor": platform.processor() or platform.machine(),
            "ram_gb": ram, "python": sys.version.split()[0]}


def gate_stats(ds) -> dict:
    g = Gate()
    passed = [m for m in ds.messages if g.should_run(m)]
    gold_msgs = {p["message_id"] for p in ds.gold_promises}
    kept = len(gold_msgs & {m.id for m in passed})
    return {"passed": len(passed), "total": len(ds.messages), "gold_msgs": len(gold_msgs), "gold_kept": kept}


def _f(x): return f"{x:.3f}"


def build_tables(ds, results: list, pricing: dict, opts: dict) -> tuple:
    head = ["| System | Extract P | Extract R | Extract F1 [95% CI] | Close P | Close R | Close F1 (rule linker, end-to-end) | Close F1 (LLM linker) | Median ms/msg | p95 ms | $ / 1,000 msgs |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    det = ["| System | Strict F1 | Owner acc | Counterparty acc | Action token-F1 | Due exact | Due exact (gold has due) | Close F1 oracle promises (rule / LLM) | Tokens in / out per msg | Cache replay | Throughput msg/s |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    notes = []
    for r in results:
        if r.skipped:
            head.append(f"| {r.name} | SKIPPED | | | | | | | | | |")
            det.append(f"| {r.name} | SKIPPED: {r.skipped} | | | | | | | | | |")
            continue
        e, c = r.extraction["relaxed"], r.closing["rule_e2e"]["pairs"]
        lo, hi = r.extraction["relaxed_f1_ci95"]
        lc = r.closing.get("llm_e2e")
        usage = r.usage
        cost = cost_per_1000(r.kind, r.name, usage.prompt_tokens + r.link_usage.prompt_tokens, usage.completion_tokens + r.link_usage.completion_tokens,
                             r.n_messages, r.wall_seconds, pricing, opts.get("price_in"), opts.get("price_out"), opts.get("watts"), opts.get("kwh_price"))
        cs = "n/a" if cost["usd_per_1000"] is None else ("$0" if cost["usd_per_1000"] == 0 else f"${cost['usd_per_1000']:.4f}")
        if cost["usd_per_1000"] is None and r.kind != "rules":
            notes.append(f"{r.name}: cost n/a -- {cost['basis']}")
        elif r.kind != "rules":
            notes.append(f"{r.name}: cost basis -- {cost['basis']}")
        head.append(f"| {r.name} | {_f(e['p'])} | {_f(e['r'])} | {_f(e['f1'])} [{_f(lo)}-{_f(hi)}] | {_f(c['p'])} | {_f(c['r'])} | {_f(c['f1'])} | "
                    f"{_f(lc['pairs']['f1']) if lc else 'n/a'} | {r.median_ms:.1f} | {r.p95_ms:.1f} | {cs} |")
        f = r.extraction["fields"]
        orc = r.closing["rule_oracle"]["pairs"]["f1"]
        lorc = r.closing.get("llm_oracle")
        n = max(r.n_messages, 1)
        tin, tout = (usage.prompt_tokens / n, usage.completion_tokens / n) if usage.calls else (0, 0)
        det.append(f"| {r.name} | {_f(r.extraction['strict']['f1'])} | {_f(f['owner'])} | {_f(f['counterparty'])} | {_f(f['action_token_f1'])} | {_f(f['due_exact'])} | "
                   f"{_f(f['due_exact_when_gold_has_due'])} | {_f(orc)} / {_f(lorc['pairs']['f1']) if lorc else 'n/a'} | {tin:.0f} / {tout:.0f} | {r.cached_fraction:.0%} | {n / r.wall_seconds if r.wall_seconds else 0:.1f} |")
        if r.cached_fraction:
            notes.append(f"{r.name}: {r.cached_fraction:.0%} of calls replayed from cache; latency shown is the ORIGINAL measured latency.")
        if r.errors:
            notes.append(f"{r.name}: {len(r.errors)} call/parse errors (scored as no promise), e.g. {r.errors[0]}")
        for k, v in r.notes.items():
            notes.append(f"{r.name}: {k} x{v}")
    return "\n".join(head), "\n".join(det), notes


def render_markdown(ds, results, pricing, opts) -> str:
    head, det, notes = build_tables(ds, results, pricing, opts)
    g = gate_stats(ds)
    from collections import Counter
    srcs = Counter(m.source for m in ds.messages)
    hw = hardware()
    tag_rows = []
    for r in results:
        if r.skipped:
            continue
        tr = r.extraction["recall_by_gold_tag"]
        fp = r.extraction["false_positive_rate_by_negative_tag"]
        tag_rows.append(f"**{r.name}** recall by gold tag: " + ", ".join(f"{t} {a}/{b}" for t, (a, b) in tr.items()))
        tag_rows.append(f"**{r.name}** false positives on hard negatives: " + ", ".join(f"{t} {a}/{b}" for t, (a, b) in fp.items()))
        rs = r.closing["rule_e2e"]["recall_by_status"]
        tag_rows.append(f"**{r.name}** closing recall by status (rule linker, e2e): " + ", ".join(f"{k} {a}/{b}" for k, (a, b) in rs.items()))
    return "\n".join([
        f"Dataset: {len(ds.messages)} messages ({dict(srcs)}), {len(ds.gold_promises)} gold promises, {len(ds.gold_closures)} gold closure events (synthetic).",
        f"Hardware: {hw['processor']} | {hw['cpu_count']} logical CPUs | {hw['ram_gb']} GB RAM | Python {hw['python']} | {hw['platform']}", "",
        "### Headline results", head, "", "### Detail", det, "",
        f"Gate (cheap pre-filter, optional `--gate`): passes {g['passed']}/{g['total']} messages to the model and keeps {g['gold_kept']}/{g['gold_msgs']} gold-promise messages.", "",
        "Metric definitions: Extract P/R/F1 = relaxed event match (same message, span IoU >= 0.5, same owner); strict = exact normalised span + owner. "
        "Close = exact (promise, evidence message, status) match; end-to-end maps predicted promises to gold only by span overlap on their own message (no gold ids). "
        "'Oracle promises' feeds gold promises to the linker to isolate linking quality.", "",
        *[f"- {n}" for n in notes], "", *[t + "  " for t in tag_rows]])
