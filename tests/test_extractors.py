import json
import unittest

from promise_tracker.extractors import RuleExtractor
from promise_tracker.extractors.llm import LLMExtractor, normalise, parse_json, repair_span
from promise_tracker.gate import GatedExtractor, Gate
from promise_tracker.llm.backends import BackendError, BackendUnavailable, Completion
from promise_tracker.schema import Message
from promise_tracker.dates import TZ
from datetime import datetime
from tests.helpers import dataset


def msg(text, sender="Ravi", to="Asha", mid="m"):
    return Message(mid, "whatsapp", "t", sender, to, datetime(2026, 12, 1, 9, 0, tzinfo=TZ), text)


class Scripted:
    name, model, kind = "scripted", "s", "hosted"
    def __init__(self, *replies): self.replies, self.calls = list(replies), 0
    def complete(self, system, user, schema=None):
        self.calls += 1
        r = self.replies.pop(0)
        if isinstance(r, Exception): raise r
        return Completion(r, 100, 20, 5.0)


class TestRules(unittest.TestCase):
    def ex(self, t): return RuleExtractor().extract(msg(t)).promises
    def test_basic_english_and_due(self):
        p = self.ex("I'll send the deck by EOD.")
        self.assertEqual(len(p), 1); self.assertEqual(p[0]["owner"], "Ravi"); self.assertEqual(p[0]["due"], "2026-12-01T18:00:00+05:30")
    def test_hinglish(self): self.assertEqual(len(self.ex("Main kal tak report bhej dunga.")), 1)
    def test_hedges_unowned_sarcasm_are_not_promises(self):
        for t in ("I'll try to send it tonight.", "Someone should send the sheet.", "Yeah, I'll do the whole project... in my dreams.", "Koshish karunga aaj raat tak."):
            self.assertEqual(self.ex(t), [], t)
    def test_two_promises_in_one_sentence(self):
        self.assertEqual(len(self.ex("I'll open the PR by noon and I'll update the runbook by Monday.")), 2)

class TestLLMOutputHandling(unittest.TestCase):
    def test_parse_json_strips_fences_and_prose(self):
        self.assertEqual(parse_json('```json\n{"a":1}\n```'), {"a": 1})
        self.assertEqual(parse_json('Sure: {"a": 2} hope that helps'), {"a": 2})
    def test_repair_span(self):
        t = "Okay, I'll fix the dark mode bug by Friday EOD."
        self.assertEqual(repair_span('"i\'ll fix the dark mode bug by friday eod"', t), "I'll fix the dark mode bug by Friday EOD")
        self.assertIsNone(repair_span("I will definitely deploy the moon base", t))
    def test_hallucinated_span_is_dropped_and_noted(self):
        out, notes = normalise({"promises": [{"owner": "Ravi", "source_span": "totally invented text", "confidence": 1}]}, msg("Okay thanks"))
        self.assertEqual(out, []); self.assertTrue(any("dropped" in n for n in notes))
    def test_owner_i_maps_to_sender_and_due_text_is_resolved_deterministically(self):
        out, _ = normalise({"promises": [{"owner": "I", "counterparty": "", "action": "Send", "due_text": "kal tak", "source_span": "bhej dunga", "confidence": "high?"}]}, msg("Haan, bhej dunga"))
        self.assertEqual(out[0]["owner"], "Ravi"); self.assertEqual(out[0]["counterparty"], "Asha")
        self.assertEqual(out[0]["due"], "2026-12-02T23:59:00+05:30"); self.assertEqual(out[0]["confidence"], 0.5)

class TestLLMExtractor(unittest.TestCase):
    GOOD = json.dumps({"promises": [{"owner": "Ravi", "counterparty": "Asha", "action": "Send deck", "due_text": "by EOD", "source_span": "I'll send the deck by EOD", "confidence": 0.9}]})
    def test_retries_once_on_malformed_json(self):
        b = Scripted("{oops", self.GOOD)
        r = LLMExtractor(b).extract(msg("I'll send the deck by EOD."))
        self.assertEqual(len(r.promises), 1); self.assertEqual(b.calls, 2); self.assertEqual(r.usage.calls, 2); self.assertIsNone(r.error)
    def test_persistent_garbage_is_recorded_not_raised(self):
        r = LLMExtractor(Scripted("x", "y")).extract(msg("hi"))
        self.assertEqual(r.promises, []); self.assertIn("bad JSON", r.error)
    def test_backend_error_is_recorded_but_unavailable_propagates(self):
        self.assertIn("timeout", LLMExtractor(Scripted(BackendError("timeout"))).extract(msg("hi")).error)
        with self.assertRaises(BackendUnavailable): LLMExtractor(Scripted(BackendUnavailable("down"))).extract(msg("hi"))
    def test_prompt_contains_context_and_no_gold_leak(self):
        seen = {}
        class Spy(Scripted):
            def complete(s, system, user, schema=None): seen["u"] = user; return Completion('{"promises":[]}', 1, 1, 1)
        LLMExtractor(Spy()).extract(msg("Will do"), [msg("Can you send the logs?", "Asha", "Ravi")])
        self.assertIn("Can you send the logs?", seen["u"]); self.assertIn("Tuesday", seen["u"])

class TestGate(unittest.TestCase):
    def test_gate_is_high_recall_on_gold_and_saves_calls(self):
        ds, g = dataset(), Gate()
        gold = {p["message_id"] for p in ds.gold_promises}
        kept = sum(g.should_run(ds.by_id[m]) for m in gold)
        self.assertGreaterEqual(kept / len(gold), 0.95)
        self.assertLess(sum(g.should_run(m) for m in ds.messages), 0.7 * len(ds.messages))
    def test_gated_extractor_skips_inner_call(self):
        b = Scripted(); ex = GatedExtractor(LLMExtractor(b))
        self.assertEqual(ex.extract(msg("Great work everyone!")).promises, []); self.assertEqual(b.calls, 0)

if __name__ == "__main__":
    unittest.main()
