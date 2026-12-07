import json
import unittest
from datetime import datetime

from promise_tracker.dataio import DATA
from promise_tracker.dates import TZ, resolve_due

def at(s):  # message time helper
    return datetime.fromisoformat(s).replace(tzinfo=TZ)

class TestRelativeDates(unittest.TestCase):
    TUE = at("2026-12-01T09:00:00")      # Tuesday
    def r(self, text, base=None): return resolve_due(text, base or self.TUE)

    def test_core_phrases_from_the_brief(self):
        self.assertEqual(self.r("kal bhej dunga"), "2026-12-02T23:59:00+05:30")
        self.assertEqual(self.r("by EOD"), "2026-12-01T18:00:00+05:30")
        self.assertEqual(self.r("next Monday"), "2026-12-07T23:59:00+05:30")
        self.assertEqual(self.r("in 2 hours"), "2026-12-01T11:00:00+05:30")

    def test_hinglish(self):
        self.assertEqual(self.r("kal subah tak"), "2026-12-02T12:00:00+05:30")
        self.assertEqual(self.r("parso tak"), "2026-12-03T23:59:00+05:30")
        self.assertEqual(self.r("aaj shaam tak"), "2026-12-01T18:00:00+05:30")
        self.assertEqual(self.r("aaj raat tak"), "2026-12-01T23:59:00+05:30")
        self.assertEqual(self.r("2 ghante mein"), "2026-12-01T11:00:00+05:30")
        self.assertEqual(self.r("4 baje"), "2026-12-01T16:00:00+05:30")

    def test_weekdays_are_strictly_in_the_future(self):
        fri = at("2026-12-04T10:00:00")
        self.assertEqual(self.r("by Friday", fri), "2026-12-11T23:59:00+05:30")   # said on a Friday -> next week's
        sun = at("2026-12-06T10:00:00")
        self.assertEqual(self.r("next Monday", sun), "2026-12-07T23:59:00+05:30")
        self.assertEqual(self.r("Friday EOD"), "2026-12-04T18:00:00+05:30")

    def test_clock_time_that_already_passed_rolls_to_tomorrow(self):
        self.assertEqual(self.r("by 8 am", at("2026-12-01T10:00:00")), "2026-12-02T08:00:00+05:30")
        self.assertEqual(self.r("by 5", at("2026-12-01T10:00:00")), "2026-12-01T17:00:00+05:30")

    def test_absolute_dates_and_year_rollover(self):
        self.assertEqual(self.r("on 4th December"), "2026-12-04T23:59:00+05:30")
        self.assertEqual(self.r("by Jan 5", at("2026-12-20T10:00:00")), "2027-01-05T23:59:00+05:30")

    def test_business_days_skip_weekends(self):
        self.assertEqual(self.r("within 3 business days", at("2026-12-02T15:00:00")), "2026-12-07T23:59:00+05:30")

    def test_minutes_and_number_words(self):
        self.assertEqual(self.r("in 90 minutes"), "2026-12-01T10:30:00+05:30")
        self.assertEqual(self.r("in five minutes"), "2026-12-01T09:05:00+05:30")

    def test_event_relative_has_no_date(self):
        for t in ("after lunch", "once CI passes", "the moment the build lands", "when you can", ""):
            self.assertIsNone(self.r(t), t)

    def test_new_date_after_instead_of(self):
        self.assertEqual(self.r("I'll finish it Friday instead of tomorrow"), "2026-12-04T23:59:00+05:30")

    def test_parser_agrees_with_every_gold_label(self):
        """Dev check, not a generalisation claim: the parser was written with these labels in view."""
        with open(DATA / "messages.jsonl", encoding="utf-8") as f:
            msgs = {json.loads(line)["message_id"]: json.loads(line) for line in f}
        bad = []
        with open(DATA / "gold_promises.jsonl", encoding="utf-8") as f:
            for line in f:
                p = json.loads(line)
                if "context_due" in p["tags"]:
                    continue
                if resolve_due(p["source_span"], msgs[p["message_id"]]["timestamp"]) != p["due"]:
                    bad.append(p["promise_id"])
        self.assertEqual(bad, [])

if __name__ == "__main__":
    unittest.main()
