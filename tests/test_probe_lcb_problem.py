"""The LCB probe: finds a problem by id, sends one request per sampling setting, reports the ending."""
import contextlib
import io
import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from scripts.adapters.lcb import Helpers
from scripts.tools.probe_lcb_problem import SAMPLING_SETTINGS, ask_once, find_problem, report

REPLY = {"choices": [{"finish_reason": "length", "message": {"content": "no code here"}}],
         "usage": {"completion_tokens": 123}}


class _Handler(BaseHTTPRequestHandler):
    bodies: list = []

    def do_POST(self):
        length = int(self.headers["Content-Length"])
        _Handler.bodies.append(json.loads(self.rfile.read(length)))
        payload = json.dumps(REPLY).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format, *args):
        return


class ProbeLcbProblemTests(unittest.TestCase):
    def test_find_problem_matches_the_id_as_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "partial.jsonl"
            path.write_text('{"question_id": 1}\n\n{"question_id": 3674, "x": "y"}\n')
            self.assertEqual(find_problem(str(path), "3674")["x"], "y")
            with self.assertRaises(SystemExit):
                find_problem(str(path), "99")

    def test_ask_once_sends_the_sampling_settings(self):
        _Handler.bodies = []
        server = HTTPServer(("127.0.0.1", 0), _Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            endpoint = f"http://127.0.0.1:{server.server_port}/v1"
            for _, sampling in SAMPLING_SETTINGS:
                reply = ask_once(endpoint, "m", [{"role": "user", "content": "q"}], 50, sampling)
                self.assertEqual(reply["usage"]["completion_tokens"], 123)
        finally:
            server.shutdown()
            server.server_close()
        self.assertEqual([b["temperature"] for b in _Handler.bodies], [0.0, 0.7])
        self.assertEqual(_Handler.bodies[1]["top_k"], 20)
        self.assertTrue(all(b["max_tokens"] == 50 for b in _Handler.bodies))

    def test_report_prints_finish_reason_and_code_length(self):
        helpers = Helpers(format_prompt=lambda problem: [], extract_code=lambda text: "")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            report("temp0.0", REPLY, helpers, 4.2)
        self.assertEqual(out.getvalue().strip(), "temp0.0 finish length tokens 123 code_chars 0 secs 4")


if __name__ == "__main__":
    unittest.main()
