import json
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

from server import stdlib_server as s

HITS = [
    {"record_id": "a", "book_title": "Book A", "commentator": "C", "printed_pages": ["10"], "passage": "पहला अंश " * 200,
     "verse_text": "", "commentary": ""},
    {"record_id": "b", "book_title": "Book B", "commentator": "C", "printed_pages": ["20"], "passage": "दूसरा अंश",
     "verse_text": "", "commentary": ""},
    {"record_id": "c", "book_title": "Book C", "commentator": "C", "printed_pages": ["30"], "passage": "तीसरा अंश",
     "verse_text": "", "commentary": ""},
]


class PromptTest(unittest.TestCase):
    def test_passages_are_numbered_and_cut_to_the_budget(self):
        with mock.patch.object(s, "LLM_CHARS", 100), mock.patch.object(s, "LLM_PASSAGES", 2):
            messages, used = s.llm_messages("प्रश्न", HITS)
        user = messages[1]["content"]
        self.assertEqual([h["record_id"] for h in used], ["a", "b"])
        self.assertIn("[1]", user)
        self.assertIn("[2]", user)
        self.assertNotIn("[3]", user)
        self.assertNotIn("तीसरा", user)
        self.assertLess(len(user), 100 + 400)

    def test_system_prompt_forbids_invented_quotes_and_asks_for_numbers(self):
        system = s.llm_messages("q", HITS)[0][0]["content"]
        self.assertIn("ONLY", system)
        self.assertIn("[1]", system)


class AnswerTest(unittest.TestCase):
    def test_cited_ids_come_from_valid_numbers_only(self):
        text, cited = s.parse_answer("पहली बात [1]। दूसरी बात [3] और [9]।", HITS)
        self.assertEqual(cited, ["a", "c"])
        self.assertIn("[1]", text)

    def test_without_numbers_nothing_is_claimed_as_cited(self):
        _, cited = s.parse_answer("कोई संख्या नहीं", HITS)
        self.assertEqual(cited, [])

    def test_thinking_block_is_removed(self):
        text, _ = s.parse_answer("<think>hidden plan</think>\nउत्तर [2]", HITS)
        self.assertEqual(text, "उत्तर [2]")

    def test_repeated_marks_at_the_end_are_dropped(self):
        self.assertEqual(s.parse_answer("एक [1]। दो [2]।\n\n[1] [2] [3]", HITS), ("एक [1]। दो [2]।", ["a", "b", "c"]))

    def test_marks_at_the_end_stay_when_they_are_the_only_ones(self):
        self.assertEqual(s.parse_answer("एक बात।\n[1][2]", HITS)[0], "एक बात।\n[1][2]")

    def test_numbers_outside_the_passages_given_are_ignored(self):
        _, cited = s.parse_answer("[1] [2] [3]", HITS[:2])
        self.assertEqual(cited, ["a", "b"])


class FakeModel(BaseHTTPRequestHandler):
    reply = "उत्तर [2]"
    delay = 0.0
    seen = {}

    def log_message(self, *a):
        pass

    def do_POST(self):
        FakeModel.seen = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        time.sleep(FakeModel.delay)
        body = json.dumps({"choices": [{"message": {"content": FakeModel.reply}, "finish_reason": "stop"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class CallTest(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeModel)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        patcher = mock.patch.object(s, "LLM_BASE_URL", f"http://127.0.0.1:{self.server.server_port}/v1")
        patcher.start()
        self.addCleanup(patcher.stop)
        FakeModel.delay, FakeModel.reply = 0.0, "उत्तर [2]"

    def test_answer_cites_the_numbered_passage(self):
        res = s.call_llm_synthesis("प्रश्न", HITS)
        self.assertEqual(res["explanation"], "उत्तर [2]")
        self.assertEqual(res["cited_ids"], ["b"])
        self.assertEqual(res["sources"], ["a", "b", "c"])
        self.assertFalse(res.get("llm_offline"))

    def test_request_uses_configured_token_limit(self):
        with mock.patch.object(s, "LLM_MAX_TOKENS", 321):
            s.call_llm_synthesis("प्रश्न", HITS)
        self.assertEqual(FakeModel.seen["max_tokens"], 321)

    def test_reasoning_effort_is_sent_only_when_set(self):
        s.call_llm_synthesis("प्रश्न", HITS)
        self.assertNotIn("reasoning_effort", FakeModel.seen)
        with mock.patch.object(s, "LLM_REASONING", "none"):
            s.call_llm_synthesis("प्रश्न", HITS)
        self.assertEqual(FakeModel.seen["reasoning_effort"], "none")

    def test_slow_model_is_reported_as_offline_not_hung(self):
        FakeModel.delay = 1.5
        with mock.patch.object(s, "LLM_TIMEOUT", 0.3):
            res = s.call_llm_synthesis("प्रश्न", HITS)
        self.assertTrue(res["llm_offline"])
        self.assertEqual(res["cited_ids"], ["a", "b", "c"])

    def test_empty_answer_is_treated_as_offline(self):
        FakeModel.reply = "<think>only thoughts</think>"
        res = s.call_llm_synthesis("प्रश्न", HITS)
        self.assertTrue(res["llm_offline"])


if __name__ == "__main__":
    unittest.main()
