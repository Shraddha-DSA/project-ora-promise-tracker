import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data"))
import build_dataset as B                                    # noqa: E402
from tests.helpers import dataset                            # noqa: E402

class TestDataset(unittest.TestCase):
    def test_source_compiles_validates_and_jsonl_is_fresh(self):
        parsed = B.build((ROOT / "data/source/chats.txt").read_text(encoding="utf-8"))
        self.assertEqual(B.validate(*parsed), [])
        for name, rows in zip(["messages.jsonl", "gold_promises.jsonl", "gold_closures.jsonl", "gold_negatives.jsonl"], parsed):
            self.assertEqual((ROOT / "data" / name).read_text(encoding="utf-8"), "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), name)

    def test_brief_requirements(self):
        ds = dataset()
        self.assertGreaterEqual(len(ds.messages), 150)
        self.assertEqual({m.source for m in ds.messages}, {"whatsapp", "email", "call"})
        self.assertEqual(len({m.text for m in ds.messages}), len(ds.messages), "duplicate texts = padding")
        call = [m for m in ds.messages if m.source == "call"]
        self.assertGreaterEqual((call[-1].ts - call[0].ts).total_seconds(), 300)
        self.assertGreaterEqual(len(call), 30, "a 5-minute call is more than a handful of utterances")

    def test_hard_cases_are_present(self):
        ds = dataset()
        neg = {t for tags in ds.negative_tags.values() for t in tags}
        self.assertTrue({"hedge", "unowned", "sarcasm", "third_party_plan", "reschedule", "cancel_msg"} <= neg)
        pos = {t for p in ds.gold_promises for t in p["tags"]}
        self.assertTrue({"hinglish", "proxy", "multi_promise", "context_action", "event_trigger"} <= pos)
        self.assertTrue({"done", "cancelled", "rescheduled"} <= {c["status"] for c in ds.gold_closures})

    def test_spans_are_exact_and_closures_come_after_promises(self):
        ds = dataset()
        for p in ds.gold_promises:
            self.assertIn(p["source_span"], ds.by_id[p["message_id"]].text)
        pby = {p["promise_id"]: p for p in ds.gold_promises}
        for c in ds.gold_closures:
            self.assertGreater(ds.by_id[c["message_id"]].ts, ds.by_id[pby[c["target_promise_id"]]["message_id"]].ts)

    def test_cross_source_closures_exist(self):
        ds = dataset()
        pby = {p["promise_id"]: p for p in ds.gold_promises}
        cross = [c for c in ds.gold_closures if ds.by_id[c["message_id"]].source != ds.by_id[pby[c["target_promise_id"]]["message_id"]].source]
        self.assertGreaterEqual(len(cross), 8)
        self.assertTrue({"whatsapp", "email", "call"} <= ({ds.by_id[c["message_id"]].source for c in cross} | {ds.by_id[pby[c["target_promise_id"]]["message_id"]].source for c in cross}))

if __name__ == "__main__":
    unittest.main()
