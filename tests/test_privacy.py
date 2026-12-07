import time
import unittest

from promise_tracker.closing import Ledger, RuleLinker
from promise_tracker.extractors import RuleExtractor
from promise_tracker.privacy import RedactingExtractor, redact_message, redact_text
from promise_tracker.evaluation.metrics import evaluate_closing
from promise_tracker.extractors.base import gold_as_predictions
from tests.helpers import dataset


class TestRedaction(unittest.TestCase):
    def test_masks_contact_details_but_keeps_names_and_dates(self):
        t = redact_text("Mail priya.k@client.com or call +91 98765 43210, doc: https://x.example/a?b=1 by 2026-12-04, Ravi")
        self.assertNotIn("@", t); self.assertNotIn("98765", t); self.assertNotIn("x.example", t)
        self.assertIn("Ravi", t); self.assertIn("2026-12-04", t)
    def test_attachment_names_reduced_to_extension(self):
        m = redact_message(dataset().by_id["wa_td08"], attachments=True)
        self.assertEqual(m.attachments, ("attachment.jpg",))
    def test_spans_map_back_to_the_original_text(self):
        ds = dataset(); m = ds.by_id["wa_g002"]
        r = RedactingExtractor(RuleExtractor()).extract(m, [])
        self.assertEqual(len(r.promises), 1); self.assertIn(r.promises[0]["source_span"], m.text)
    def test_overhead_is_negligible(self):
        ds = dataset(); t = time.perf_counter()
        for m in ds.messages: redact_message(m, True)
        self.assertLess((time.perf_counter() - t) / len(ds.messages) * 1000, 1.0)      # < 1 ms / message
    def test_documented_cost_attachment_redaction_hurts_closing(self):
        """The privacy step has a price: attachment names are evidence. Measured here on the oracle-promise closing task."""
        import dataclasses
        ds = dataset(); gp = gold_as_predictions(ds.gold_promises)
        base = evaluate_closing(ds, gp, RuleLinker(), oracle=True)["pairs"]["f1"]
        original = ds.messages
        try:
            ds.messages = [redact_message(m, True) for m in original]
            red = evaluate_closing(ds, gp, RuleLinker(), oracle=True)["pairs"]["f1"]
        finally:
            ds.messages = original
        print(f"\n[privacy cost] closing F1 (oracle promises): {base:.3f} -> {red:.3f} with attachment names redacted")
        self.assertLessEqual(red, base)

if __name__ == "__main__":
    unittest.main()
