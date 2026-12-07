import json
import os
import tempfile
import unittest
from unittest import mock

from promise_tracker.closing import RuleLinker
from promise_tracker.evaluation.costs import cost_per_1000
from promise_tracker.evaluation.matching import iou, match_message
from promise_tracker.evaluation.metrics import evaluate_closing, evaluate_extraction, prf, token_f1
from promise_tracker.extractors import RuleExtractor
from promise_tracker.extractors.base import gold_as_predictions
from tests.helpers import MockLLMServer, dataset


class TestMetrics(unittest.TestCase):
    def test_prf(self):
        self.assertAlmostEqual(prf(8, 2, 2)["f1"], 0.8); self.assertEqual(prf(0, 0, 0)["f1"], 0.0)
    def test_span_iou_and_matching(self):
        t = "Okay, I'll fix the dark mode bug by Friday EOD."
        self.assertEqual(iou(t, "I'll fix the dark mode bug", "I'll fix the dark mode bug"), 1.0)
        self.assertLess(iou(t, "I'll fix", "by Friday EOD"), 0.1)
        g = [{"owner": "Dev", "source_span": "I'll fix the dark mode bug by Friday EOD"}]
        p = [{"owner": "Dev", "source_span": "fix the dark mode bug by Friday EOD"}, {"owner": "Dev", "source_span": "Okay"}]
        self.assertEqual(match_message(t, g, p, True), [(0, 0)])
        self.assertEqual(match_message(t, g, [{"owner": "Ravi", "source_span": g[0]["source_span"]}], True), [])
    def test_token_f1(self):
        self.assertEqual(token_f1("Send the deck", "send deck"), 1.0); self.assertEqual(token_f1("a b", "c d"), 0.0)

    def test_perfect_predictions_score_one_and_empty_score_zero(self):
        ds = dataset()
        r = evaluate_extraction(ds, gold_as_predictions(ds.gold_promises), bootstrap=20)
        self.assertEqual((r["strict"]["f1"], r["relaxed"]["f1"], r["fields"]["due_exact"], r["fields"]["action_token_f1"]), (1.0, 1.0, 1.0, 1.0))
        self.assertEqual(evaluate_extraction(ds, {}, bootstrap=20)["relaxed"]["f1"], 0.0)

class TestNoGoldLeakage(unittest.TestCase):
    """The original submission assigned each predicted promise its GOLD id before linking, which inflated closing scores."""
    def test_no_predictions_means_no_closing_credit(self):
        c = evaluate_closing(dataset(), {}, RuleLinker())
        self.assertEqual(c["pairs"]["tp"], 0); self.assertEqual(c["pairs"]["f1"], 0.0)
    def test_wrong_owner_or_unrelated_span_cannot_map_to_gold(self):
        ds = dataset()
        junk = {m.id: [{"owner": "Nobody", "counterparty": "x", "action": "zzz qqq", "due": None, "source_span": "qqq zzz", "confidence": 1}] for m in ds.messages}
        self.assertEqual(evaluate_closing(ds, junk, RuleLinker())["pairs"]["tp"], 0)
    def test_oracle_mode_is_labelled_and_better_than_e2e_for_a_weak_extractor(self):
        ds = dataset(); ex = RuleExtractor()
        preds = {m.id: ex.extract(m, c).promises for m, c in ds.with_context()}
        e2e, orc = evaluate_closing(ds, preds, RuleLinker()), evaluate_closing(ds, preds, RuleLinker(), oracle=True)
        self.assertGreater(orc["pairs"]["f1"], e2e["pairs"]["f1"])

class TestRegressionFloors(unittest.TestCase):
    """Floors, not targets: they catch accidental breakage of the baseline."""
    def test_rules_baseline_floor(self):
        ds = dataset(); ex = RuleExtractor()
        preds = {m.id: ex.extract(m, c).promises for m, c in ds.with_context()}
        self.assertGreater(evaluate_extraction(ds, preds, bootstrap=10)["relaxed"]["f1"], 0.80)
        self.assertGreater(evaluate_closing(ds, preds, RuleLinker())["pairs"]["f1"], 0.75)

class TestCosts(unittest.TestCase):
    def test_hosted_cost_from_tokens_and_unset_prices_are_not_invented(self):
        c = cost_per_1000("hosted", "gemini:x", 1_000_000, 500_000, 1000, 10, {}, price_in=0.30, price_out=2.0)
        self.assertAlmostEqual(c["usd_per_1000"], 1.3)
        self.assertIsNone(cost_per_1000("hosted", "gemini:x", 10, 10, 10, 1, {})["usd_per_1000"])
    def test_local_energy_estimate(self):
        c = cost_per_1000("local", "ollama:m", 0, 0, 1000, 3600, {}, watts=50, kwh_price=0.2)
        self.assertAlmostEqual(c["usd_per_1000"], 0.01)
        self.assertIsNone(cost_per_1000("local", "ollama:m", 0, 0, 1000, 3600, {})["usd_per_1000"])

class TestOneCommand(unittest.TestCase):
    def run_cli(self, argv, env=None):
        import run_evaluation
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, env or {}):
            res = run_evaluation.main(argv + ["--out-dir", d, "--cache-path", os.path.join(d, "c.sqlite"), "--bootstrap", "20"])
            files = sorted(os.listdir(d))
            with open(os.path.join(d, "results.json"), encoding="utf-8") as f:
                results = json.load(f)
        return res, files, results

    def test_rules_only_writes_all_outputs(self):
        res, files, out = self.run_cli(["--systems", "rules"])
        self.assertTrue({"results.md", "results.json", "error_analysis.md"} <= set(files))
        self.assertIsNone(out["systems"][0]["skipped"])

    def test_unavailable_models_are_skipped_with_a_reason_not_scored(self):
        env = {"OLLAMA_HOST": "http://127.0.0.1:9", "GEMINI_API_KEY": ""}
        res, _, out = self.run_cli(["--systems", "ollama,gemini"], env)
        self.assertTrue(all(r["skipped"] for r in out["systems"]))

    def test_full_llm_path_over_http_with_costs_gate_and_cache_replay(self):
        with MockLLMServer() as s:
            env = {"OLLAMA_HOST": s.url, "GEMINI_BASE_URL": s.url, "GEMINI_API_KEY": "k"}
            res, _, out = self.run_cli(["--systems", "ollama,gemini", "--workers", "3", "--price-in", "0.3", "--price-out", "2.5", "--local-watts", "30", "--kwh-price", "0.2"], env)
        for r in res:
            self.assertIsNone(r.skipped); self.assertGreater(r.usage.prompt_tokens, 0); self.assertEqual(len(r.latency_ms), 160)
            self.assertGreater(r.extraction["relaxed"]["f1"], 0.5)
            self.assertIn("llm_e2e", r.closing)
        self.assertGreater(len(s.requests), 300)

if __name__ == "__main__":
    unittest.main()
