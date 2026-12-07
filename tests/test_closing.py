import unittest
from datetime import datetime

from promise_tracker.closing import Ledger, RuleLinker
from promise_tracker.closing.llm_linker import LLMLinker
from promise_tracker.dates import TZ
from promise_tracker.llm.backends import Completion
from promise_tracker.schema import Message


def M(i, text, sender, to, h, d=1, source="whatsapp", thread="t", att=(), reply=None, subject=None):
    return Message(i, source, thread, sender, to, datetime(2026, 12, d, h, 0, tzinfo=TZ), text, subject, tuple(att), reply)

def P(owner, to, action, span=None):
    return {"owner": owner, "counterparty": to, "action": action, "source_span": span or action, "due": None}


class TestRuleLinker(unittest.TestCase):
    def setUp(self):
        self.led, self.lk = Ledger(), RuleLinker()
    def add(self, m, p): self.led.add(m.id + "#0", m, p)
    def resolve(self, m): return self.lk.resolve(m, self.led)

    def test_done_across_sources_whatsapp_promise_email_evidence(self):
        self.add(M("w1", "I'll send the release build to QA", "Ravi", "Team", 9, thread="g"), P("Ravi", "Team", "Send release build to QA"))
        ev = self.resolve(M("e1", "RC1 is on the shared drive.", "Ravi", "Neha", 15, d=2, source="email", thread="mail", subject="Kite RC1 build", att=["changelog.md"]))
        self.assertEqual([(e.promise_id, e.status) for e in ev], [("w1#0", "done")])

    def test_request_mentioning_same_words_does_not_close(self):      # regression: "signed" used to be a completion cue
        self.add(M("w1", "I'll send the signed NDA", "Asha", "Ravi", 9), P("Asha", "Ravi", "Send signed NDA"))
        self.assertEqual(self.resolve(M("w2", "Also please send me the signed NDA by Friday.", "Asha", "Ravi", 10)), [])

    def test_almost_done_and_not_yet_do_not_close(self):
        self.add(M("w1", "I'll fix the login bug", "Dev", "Team", 9), P("Dev", "Team", "Fix login bug"))
        for t in ("Login bug is almost done.", "Not yet sent, still working on the login bug.", "Did you fix the login bug?"):
            self.assertEqual(self.resolve(M("x", t, "Dev", "Team", 11)), [], t)

    def test_unrelated_done_does_not_close_the_only_open_promise(self):
        self.add(M("w1", "I'll start regression once the build lands", "Neha", "Team", 9), P("Neha", "Team", "Start regression testing"))
        self.assertEqual(self.resolve(M("w2", "Done with lunch, back in 10.", "Neha", "Team", 12)), [])
        self.assertEqual(self.resolve(M("w3", "Sent you the calendar invite for the retro.", "Neha", "Team", 13)), [])

    def test_ambiguous_evidence_abstains(self):
        self.add(M("w1", "I'll export the onboarding screens", "Dev", "Maya", 9), P("Dev", "Maya", "Export onboarding screens"))
        self.add(M("w2", "I'll export the settings screens", "Dev", "Maya", 9), P("Dev", "Maya", "Export settings screens"))
        self.assertEqual(self.resolve(M("w3", "Screens exported, done!", "Dev", "Maya", 12)), [])

    def test_attachment_name_disambiguates(self):
        self.add(M("w1", "I'll export the onboarding screens", "Dev", "Maya", 9), P("Dev", "Maya", "Export onboarding screens"))
        self.add(M("w2", "I'll export the settings screens", "Dev", "Maya", 9), P("Dev", "Maya", "Export settings screens"))
        ev = self.resolve(M("w3", "Done, sent!", "Dev", "Maya", 12, att=["settings_screens.zip"]))
        self.assertEqual(ev[0].promise_id, "w2#0")

    def test_counterparty_can_cancel_and_owner_can_reschedule(self):
        self.add(M("w1", "I'll fix the logging bug", "Kabir", "Ishaan", 9), P("Kabir", "Ishaan", "Fix logging bug"))
        c = self.resolve(M("w2", "Forget the logging bug, we're dropping that module.", "Ishaan", "Kabir", 10))
        self.assertEqual(c[0].status, "cancelled")
        led2 = Ledger(); m = M("w1", "I'll send the NDA by Friday", "Ravi", "Asha", 9)
        led2.add("w1#0", m, P("Ravi", "Asha", "Send NDA"))
        ev = self.lk.resolve(M("w2", "NDA is with legal, will send by Monday instead.", "Ravi", "Asha", 10, d=3), led2)
        self.assertEqual((ev[0].status, ev[0].new_due), ("rescheduled", "2026-12-07T23:59:00+05:30"))

    def test_unrelated_reminder_that_something_moved_is_not_a_reschedule(self):
        self.add(M("w1", "Rohan will send the copy, I'll make sure", "Asha", "Team", 9), P("Asha", "Team", "Ensure Rohan sends copy"))
        self.assertEqual(self.resolve(M("w2", "Reminder: standup moved to 10 tomorrow.", "Asha", "Team", 11)), [])

    def test_evidence_before_promise_and_other_people_are_ignored(self):
        self.add(M("w1", "I'll send the deck", "Asha", "Ravi", 12), P("Asha", "Ravi", "Send deck"))
        self.assertEqual(self.resolve(M("w0", "Deck sent!", "Asha", "Ravi", 9)), [])
        self.assertEqual(self.resolve(M("w2", "Deck sent!", "Ravi", "Asha", 13)), [])     # only the promise-maker's evidence closes

class TestLedger(unittest.TestCase):
    def test_closed_promise_leaves_the_index_and_stays_auditable(self):
        led, lk = Ledger(), RuleLinker()
        m = M("w1", "I'll send the deck", "Asha", "Ravi", 9); led.add("p", m, P("Asha", "Ravi", "Send deck"))
        led.apply(lk.resolve(M("w2", "Deck sent!", "Asha", "Ravi", 10), led)[0])
        self.assertEqual(list(led.open_for_owner("Asha", datetime(2026, 12, 1, 11, tzinfo=TZ))), [])
        self.assertEqual(led.items["p"].status, "done"); self.assertEqual(led.items["p"].evidence_id, "w2")

    def test_lookup_cost_depends_on_the_person_not_on_total_history(self):
        led = Ledger()
        for i in range(5000):
            led.add(f"p{i}", M(f"m{i}", "x", f"user{i % 500}", "team", 9), P(f"user{i % 500}", "team", f"task{i}"))
        now = datetime(2026, 12, 1, 12, tzinfo=TZ)
        self.assertEqual(len(list(led.open_for_owner("user7", now))), 10)      # 5000 promises, 10 examined

    def test_stale_promises_expire(self):
        led = Ledger(); led.add("p", M("m", "x", "A", "B", 9), P("A", "B", "Do thing"))
        self.assertEqual(list(led.open_for_owner("A", datetime(2027, 3, 1, tzinfo=TZ))), [])
        self.assertEqual(led.items["p"].status, "stale")

class FakeBackend:
    name, model, kind = "fake", "f", "hosted"
    def __init__(self, reply): self.reply = reply
    def complete(self, system, user, schema=None): return Completion(self.reply, 50, 10, 1.0)

class TestLLMLinker(unittest.TestCase):
    def setUp(self):
        self.led = Ledger()
        self.led.add("p1", M("w1", "I'll send the deck", "Asha", "Ravi", 9), P("Asha", "Ravi", "Send deck"))
    def test_valid_choice_becomes_event_and_cost_is_tracked(self):
        lk = LLMLinker(FakeBackend('{"target_id":"p1","status":"done","new_due_text":null}'))
        ev = lk.resolve(M("w2", "Deck sent!", "Asha", "Ravi", 10), self.led)
        self.assertEqual(ev[0].promise_id, "p1"); self.assertEqual(lk.usage.prompt_tokens, 50)
    def test_hallucinated_id_or_none_yields_no_event_and_no_call_without_cue(self):
        self.assertEqual(LLMLinker(FakeBackend('{"target_id":"zzz","status":"done"}')).resolve(M("w2", "Deck sent!", "Asha", "Ravi", 10), self.led), [])
        lk = LLMLinker(FakeBackend('{"target_id":"p1","status":"done"}'))
        self.assertEqual(lk.resolve(M("w3", "Lunch?", "Asha", "Ravi", 10), self.led), []); self.assertEqual(lk.usage.calls, 0)

    def test_done_shortlist_skips_non_owner_promises(self):
        lk = LLMLinker(FakeBackend('{"target_id":"p1","status":"done"}'))
        self.assertEqual(lk.resolve(M("w2", "Deck sent!", "Ravi", "Asha", 10), self.led), [])
        self.assertEqual(lk.usage.calls, 0)

if __name__ == "__main__":
    unittest.main()
