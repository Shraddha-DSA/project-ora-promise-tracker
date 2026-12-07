import json
import re
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from promise_tracker.dataio import Dataset
from promise_tracker.extractors import RuleExtractor
from promise_tracker.schema import Message


class MockLLMServer:
    """Local stand-in for Ollama (/api/chat) and Gemini (:generateContent). The 'model' answers by running the regex
    extractor on the quoted message, so the whole LLM code path (prompt -> HTTP -> JSON -> validation -> metrics) can be tested
    offline. Failure injection: fail_first=N returns HTTP 503 for the first N calls; bad_json_first returns garbage once."""
    def __init__(self, fail_first=0, bad_json_first=0):
        self.requests, self.fail_first, self.bad_json_first = [], fail_first, bad_json_first
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a): pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append({"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()}, "body": body})
                if outer.fail_first > 0:
                    outer.fail_first -= 1
                    self.send_response(503); self.end_headers(); self.wfile.write(b'{"error":"busy"}'); return
                text = outer.answer(body, self.path)
                if outer.bad_json_first > 0 and "promises" in text:
                    outer.bad_json_first -= 1
                    text = "Sure! here you go: {not json"
                if "/api/chat" in self.path:
                    resp = {"message": {"role": "assistant", "content": text}, "prompt_eval_count": 120, "eval_count": 30}
                else:
                    resp = {"candidates": [{"content": {"parts": [{"text": text}]}}],
                            "usageMetadata": {"promptTokenCount": 120, "candidatesTokenCount": 25, "thoughtsTokenCount": 5}}
                data = json.dumps(resp).encode()
                self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(data)

        self.httpd = HTTPServer(("127.0.0.1", 0), H)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @staticmethod
    def user_text(body, path):
        if "/api/chat" in path:
            return body["messages"][-1]["content"]
        return body["contents"][0]["parts"][0]["text"]

    def answer(self, body, path):
        user = self.user_text(body, path)
        if "Open promises:" in user:                                      # closing verifier prompt
            ids = re.findall(r"id=(\S+) \|", user)
            return json.dumps({"target_id": ids[0] if ids else None, "status": "done", "new_due_text": None})
        m = re.search(r'"""(.*)"""', user, re.S)
        sender = re.search(r"Message from (.+?) to (.+?):", user)
        if not (m and sender):
            return json.dumps({"promises": []})
        msg = Message("x", "whatsapp", "t", sender.group(1), sender.group(2), __import__("datetime").datetime.fromisoformat("2026-12-01T09:00:00+05:30"), m.group(1))
        out = [{"owner": p["owner"], "counterparty": p["counterparty"], "action": p["action"], "due_text": None,
                "source_span": p["source_span"], "confidence": 0.9} for p in RuleExtractor().extract(msg).promises]
        return json.dumps({"promises": out})

    def __enter__(self):
        self.thread.start(); return self

    def __exit__(self, *a):
        self.httpd.shutdown(); self.httpd.server_close()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}"


_DS = None
def dataset():
    global _DS
    _DS = _DS or Dataset()
    return _DS
