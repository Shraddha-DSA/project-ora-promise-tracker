import os
import tempfile
import unittest
from unittest import mock

from promise_tracker.extractors.llm import LLMExtractor
from promise_tracker.llm.backends import BackendError, BackendUnavailable, GeminiBackend, OllamaBackend, post_json
from promise_tracker.llm.cache import CachedBackend, ResponseCache
from promise_tracker.llm.prompts import SCHEMA
from tests.helpers import MockLLMServer, dataset


class TestOllama(unittest.TestCase):
    def test_request_shape_tokens_and_latency(self):
        with MockLLMServer() as s:
            b = OllamaBackend("qwen2.5:3b", s.url)
            c = b.complete("SYS", "USER", SCHEMA)
        req = s.requests[0]["body"]
        self.assertEqual(req["model"], "qwen2.5:3b"); self.assertFalse(req["stream"]); self.assertEqual(req["options"]["temperature"], 0)
        self.assertEqual(req["options"]["num_ctx"], 1536); self.assertEqual(req["options"]["num_predict"], 180)
        self.assertEqual(req["format"], SCHEMA); self.assertEqual(req["messages"][0], {"role": "system", "content": "SYS"})
        self.assertEqual((c.prompt_tokens, c.completion_tokens), (120, 30)); self.assertGreater(c.latency_ms, 0)

    def test_localhost_prefers_ipv4_first(self):
        b = OllamaBackend("m", "http://localhost:11434")
        self.assertEqual(b._candidate_hosts(), ["http://127.0.0.1:11434", "http://localhost:11434"])

    def test_connection_refused_is_unavailable_not_a_score_of_zero(self):
        with self.assertRaises(BackendUnavailable):
            OllamaBackend("m", "http://127.0.0.1:9").complete("s", "u")

class TestGemini(unittest.TestCase):
    def test_key_goes_in_header_never_in_url_and_thoughts_count_as_output(self):
        with MockLLMServer() as s:
            c = GeminiBackend("gemini-2.5-flash", "SECRET", s.url).complete("SYS", "USER")
        r = s.requests[0]
        self.assertNotIn("SECRET", r["path"]); self.assertEqual(r["headers"]["x-goog-api-key"], "SECRET")
        self.assertEqual(r["body"]["systemInstruction"]["parts"][0]["text"], "SYS")
        self.assertEqual(r["body"]["generationConfig"]["thinkingConfig"], {"thinkingBudget": 0})
        self.assertEqual((c.prompt_tokens, c.completion_tokens), (120, 30))

    def test_missing_key_is_unavailable(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GEMINI_API_KEY", None)
            with self.assertRaises(BackendUnavailable):
                GeminiBackend("gemini-2.5-flash", None).complete("s", "u")

class TestRetries(unittest.TestCase):
    def test_retries_503_then_succeeds_with_backoff(self):
        sleeps = []
        with MockLLMServer(fail_first=2) as s:
            out = post_json(s.url + "/api/chat", {"messages": [{"content": "x"}]}, sleep=sleeps.append)
        self.assertIn("message", out); self.assertEqual(sleeps, [0.5, 1.0]); self.assertEqual(len(s.requests), 3)

    def test_gives_up_after_retries_and_error_has_no_url(self):
        with MockLLMServer(fail_first=99) as s:
            with self.assertRaises(BackendError) as cm:
                post_json(s.url + "/v1?key=SECRET", {}, retries=1, sleep=lambda x: None)
        self.assertNotIn("SECRET", str(cm.exception))

class TestCache(unittest.TestCase):
    def test_second_call_is_served_from_cache_with_original_latency(self):
        with MockLLMServer() as s, tempfile.TemporaryDirectory() as d:
            cache = ResponseCache(os.path.join(d, "c.sqlite"))
            try:
                cb = CachedBackend(OllamaBackend("m", s.url), cache)
                a = cb.complete("S", "U"); b = cb.complete("S", "U")
            finally:
                cache.close()
        self.assertEqual(len(s.requests), 1); self.assertFalse(a.cached); self.assertTrue(b.cached)
        self.assertEqual(a.text, b.text); self.assertEqual(a.latency_ms, b.latency_ms)

    def test_readonly_miss_is_unavailable(self):
        with tempfile.TemporaryDirectory() as d:
            cache = ResponseCache(os.path.join(d, "c.sqlite"))
            try:
                cb = CachedBackend(OllamaBackend("m", "http://127.0.0.1:9"), cache, "readonly")
                with self.assertRaises(BackendUnavailable): cb.complete("S", "U")
            finally:
                cache.close()

class TestEndToEndOverHTTP(unittest.TestCase):
    def test_llm_extractor_through_a_real_http_round_trip(self):
        ds = dataset(); m = ds.by_id["wa_g002"]
        with MockLLMServer(bad_json_first=1) as s:                       # first reply is garbage -> exercises the retry path over HTTP
            r = LLMExtractor(OllamaBackend("m", s.url)).extract(m, [])
        self.assertEqual(len(r.promises), 1); self.assertEqual(r.usage.calls, 2)
        self.assertEqual(r.promises[0]["due"], "2026-12-03T18:00:00+05:30")

if __name__ == "__main__":
    unittest.main()
