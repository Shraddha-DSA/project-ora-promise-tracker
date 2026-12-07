#!/usr/bin/env python
"""One command: python run_evaluation.py   -> prints the results table, writes reports/results.{md,json} and reports/error_analysis.md

Systems: rules (offline regex baseline), ollama (small local model, CPU), gemini (hosted API). A system that cannot run
(server down, no key, nothing cached) is reported as SKIPPED with the reason -- never silently scored as zero."""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load_dotenv(path: Path = ROOT / ".env") -> None:
    """Load simple KEY=VALUE settings without overriding existing environment variables."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("\"", "'"):
            value = value[1:-1]
        os.environ.setdefault(key, value)
sys.path.insert(0, str(ROOT))

from promise_tracker.dataio import Dataset                                     # noqa: E402
from promise_tracker.evaluation import errors as err                           # noqa: E402
from promise_tracker.evaluation.costs import load_pricing                      # noqa: E402
from promise_tracker.evaluation.report import hardware, render_markdown        # noqa: E402
from promise_tracker.evaluation.runner import run_system                       # noqa: E402
from promise_tracker.extractors import RuleExtractor                           # noqa: E402
from promise_tracker.extractors.llm import LLMExtractor                        # noqa: E402
from promise_tracker.gate import GatedExtractor                                # noqa: E402
from promise_tracker.llm.backends import GeminiBackend, OllamaBackend          # noqa: E402
from promise_tracker.llm.cache import CachedBackend, ResponseCache             # noqa: E402
from promise_tracker.privacy import RedactingExtractor                         # noqa: E402


def main(argv=None):
    load_dotenv()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--systems", default="rules,ollama,gemini", help="comma list of: rules, ollama, gemini")
    ap.add_argument("--ollama-model", default=None, help="default qwen2.5:3b (use qwen2.5:1.5b or gemma2:2b if you need a strict <=3B parameter count)")
    ap.add_argument("--gemini-model", default=None)
    ap.add_argument("--workers", type=int, default=None, help="parallel calls (default: 1 for ollama, 4 for gemini)")
    ap.add_argument("--cache", choices=["readwrite", "readonly", "off"], default="readwrite")
    ap.add_argument("--cache-path", default=str(ROOT / "reports" / "llm_cache.sqlite"))
    ap.add_argument("--gate", action="store_true", help="skip model calls on messages with no commitment cue")
    ap.add_argument("--redact", action="store_true", help="mask emails/phones/URLs and attachment names before text reaches a model (recommended for hosted)")
    ap.add_argument("--no-llm-closing", action="store_true", help="do not run the LLM closing verifier")
    ap.add_argument("--llm-oracle", action="store_true", help="also run the LLM closing verifier on oracle gold promises")
    ap.add_argument("--context-k", type=int, default=2)
    ap.add_argument("--bootstrap", type=int, default=500)
    ap.add_argument("--price-in", type=float, default=None, help="hosted USD per 1M input tokens")
    ap.add_argument("--price-out", type=float, default=None, help="hosted USD per 1M output tokens")
    ap.add_argument("--local-watts", type=float, default=None)
    ap.add_argument("--kwh-price", type=float, default=None)
    ap.add_argument("--pricing", default=str(ROOT / "config" / "pricing.json"))
    ap.add_argument("--out-dir", default=str(ROOT / "reports"))
    a = ap.parse_args(argv)

    ds = Dataset()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    cache = ResponseCache(a.cache_path) if a.cache != "off" else None
    try:
        results = []
        for name in [s.strip() for s in a.systems.split(",") if s.strip()]:
            if name == "rules":
                results.append(run_system(ds, "rules (regex baseline)", "rules", RuleExtractor(), None, 1, a.context_k, a.bootstrap))
                continue
            backend = {"ollama": lambda: OllamaBackend(a.ollama_model), "gemini": lambda: GeminiBackend(a.gemini_model)}[name]()
            cb = CachedBackend(backend, cache, a.cache)
            ext = LLMExtractor(cb, a.context_k)
            if a.redact:
                ext = RedactingExtractor(ext)
            if a.gate:
                ext = GatedExtractor(ext)
            workers = a.workers or (1 if name == "ollama" else 4)
            r = run_system(ds, backend.name + (" +redact" if a.redact else "") + (" +gate" if a.gate else ""), backend.kind, ext,
                           None if a.no_llm_closing else cb, workers, a.context_k, a.bootstrap,
                           oracle_llm_closing=a.llm_oracle, progress=True)
            if a.gate and not r.skipped:
                r.notes[f"gate skipped {ext.skipped}/{ext.seen} model calls"] = 1
            results.append(r)

        opts = dict(price_in=a.price_in, price_out=a.price_out, watts=a.local_watts, kwh_price=a.kwh_price)
        md = render_markdown(ds, results, load_pricing(a.pricing), opts)
        print(md)
        (out / "results.md").write_text(md + "\n", encoding="utf-8")
        (out / "error_analysis.md").write_text(err.render(ds, results), encoding="utf-8")
        slim = []
        for r in results:
            slim.append({"system": r.name, "kind": r.kind, "skipped": r.skipped, "n_messages": r.n_messages,
                         "extraction": {k: v for k, v in r.extraction.items() if k != "details"},
                         "closing": {k: {kk: vv for kk, vv in v.items() if kk not in ("fn", "fp")} for k, v in r.closing.items()},
                         "median_latency_ms": r.median_ms, "p95_latency_ms": r.p95_ms, "prompt_tokens": r.usage.prompt_tokens,
                         "completion_tokens": r.usage.completion_tokens, "wall_seconds": r.wall_seconds, "cached_fraction": r.cached_fraction,
                         "errors": r.errors[:20]})
            if not r.skipped:
                (out / ("predictions_" + r.name.split()[0].replace(":", "_").replace("/", "_") + ".json")).write_text(
                    json.dumps(r.preds, ensure_ascii=False, indent=1), encoding="utf-8")
        (out / "results.json").write_text(json.dumps({"hardware": hardware(), "systems": slim}, indent=1, default=list), encoding="utf-8")
        print(f"\nWrote {out/'results.md'}, {out/'results.json'}, {out/'error_analysis.md'}")
        return results
    finally:
        if cache is not None:
            cache.close()


if __name__ == "__main__":
    main()
