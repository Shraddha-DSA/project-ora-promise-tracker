from __future__ import annotations
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Optional

from ..closing import RuleLinker
from ..closing.llm_linker import LLMLinker
from ..extractors.base import ReplayExtractor
from ..llm.backends import BackendUnavailable
from ..schema import Usage
from .metrics import evaluate_closing, evaluate_extraction


@dataclass
class SystemResult:
    name: str
    kind: str                       # local | hosted | rules
    skipped: Optional[str] = None
    preds: dict = field(default_factory=dict)
    extraction: dict = field(default_factory=dict)
    closing: dict = field(default_factory=dict)          # keyed: rule_e2e, rule_oracle, llm_e2e, llm_oracle
    latency_ms: list = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    link_usage: Usage = field(default_factory=Usage)
    link_latency_ms: list = field(default_factory=list)
    wall_seconds: float = 0.0
    cached_fraction: float = 0.0
    errors: list = field(default_factory=list)
    notes: dict = field(default_factory=dict)
    n_messages: int = 0

    @property
    def median_ms(self): return statistics.median(self.latency_ms) if self.latency_ms else 0.0
    @property
    def p95_ms(self):
        if not self.latency_ms: return 0.0
        s = sorted(self.latency_ms); return s[min(len(s) - 1, int(0.95 * len(s)))]


def _one(extractor, m, ctx):
    t = time.perf_counter()
    r = extractor.extract(m, ctx)
    wall = (time.perf_counter() - t) * 1000
    ms = r.usage.latency_ms if r.usage.calls else wall          # model latency (original latency if replayed from cache)
    return r, ms


def run_extraction(ds, extractor, workers: int = 1, context_k: int = 2, progress: bool = False, label: str = ""):
    items = list(ds.with_context(context_k))
    n = len(items)
    t0 = time.perf_counter()
    last_log = t0

    def _track(seq):
        nonlocal last_log
        res = []
        for i, item in enumerate(seq, 1):
            res.append(item)
            if progress:
                now = time.perf_counter()
                if i == n or i % 20 == 0 or (now - last_log) >= 5.0:
                    elapsed = now - t0
                    rate = elapsed / i
                    eta = rate * (n - i)
                    print(f"[{label}] extract {i}/{n} ({elapsed:.1f}s elapsed, ~{eta:.0f}s left)", file=sys.stderr, flush=True)
                    last_log = now
        return res

    if workers > 1:
        with ThreadPoolExecutor(workers) as ex:
            out = _track(ex.map(lambda a: _one(extractor, *a), items))
    else:
        out = _track(_one(extractor, m, c) for m, c in items)
    return items, out, time.perf_counter() - t0


def run_system(ds, name: str, kind: str, extractor, link_backend=None, workers: int = 1, context_k: int = 2,
               bootstrap: int = 500, oracle_llm_closing: bool = False, progress: bool = False) -> SystemResult:
    sr = SystemResult(name=name, kind=kind, n_messages=len(ds.messages))
    try:
        items, out, wall = run_extraction(ds, extractor, workers, context_k, progress=progress, label=name)
    except BackendUnavailable as e:
        sr.skipped = str(e)
        if progress:
            print(f"[{name}] SKIPPED: {e}", file=sys.stderr, flush=True)
        return sr
    sr.wall_seconds = wall
    cached = calls = 0
    for (m, _), (r, ms) in zip(items, out):
        sr.preds[m.id] = r.promises
        sr.latency_ms.append(ms)
        sr.usage.add(r.usage)
        calls += r.usage.calls; cached += r.usage.calls if r.usage.cached else 0
        if r.error:
            sr.errors.append(f"{m.id}: {r.error}")
        for n in r.notes:
            sr.notes[n.split(":")[0]] = sr.notes.get(n.split(":")[0], 0) + 1
    sr.cached_fraction = cached / calls if calls else 0.0
    sr.extraction = evaluate_extraction(ds, sr.preds, bootstrap=bootstrap)
    sr.closing["rule_e2e"] = evaluate_closing(ds, sr.preds, RuleLinker())
    sr.closing["rule_oracle"] = evaluate_closing(ds, sr.preds, RuleLinker(), oracle=True)
    if link_backend is not None:
        modes = (("llm_e2e", False), ("llm_oracle", True)) if oracle_llm_closing else (("llm_e2e", False),)
        try:
            for key, oracle in modes:
                if progress:
                    print(f"[{name}] closing ({key})...", file=sys.stderr, flush=True)
                lk = LLMLinker(link_backend)
                sr.closing[key] = evaluate_closing(ds, sr.preds, lk, oracle=oracle)
                if key == "llm_e2e":
                    sr.link_usage.add(lk.usage)
                    sr.link_latency_ms = [lk.usage.latency_ms / max(lk.usage.calls, 1)] if lk.usage.calls else []
                    sr.errors += [f"linker {e}" for e in lk.errors]
        except BackendUnavailable as e:
            sr.notes["llm_closing_skipped"] = str(e)
    return sr
