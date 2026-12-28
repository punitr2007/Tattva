import json
import os
import threading
import unittest
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

from server import sarvam
from server import stdlib_server as s


class FakeSarvam(BaseHTTPRequestHandler):
    status = 200
    transcript = "नादानुसंधान क्या है?"
    calls = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        FakeSarvam.calls.append((self.path, dict(self.headers), body))
        if self.path == "/speech-to-text":
            out = json.dumps({"transcript": FakeSarvam.transcript}).encode()
        else:
            out = b"mp3-bytes"
        self.send_response(FakeSarvam.status)
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


def serve(handler, case):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    case.addCleanup(server.server_close)
    case.addCleanup(server.shutdown)
    return f"http://127.0.0.1:{server.server_port}"


class VoiceTest(unittest.TestCase):
    def setUp(self):
        FakeSarvam.status, FakeSarvam.transcript, FakeSarvam.calls = 200, "नादानुसंधान क्या है?", []
        for patcher in (
            mock.patch.object(sarvam, "API", serve(FakeSarvam, self)),
            mock.patch.dict(os.environ, {"SARVAM_API_KEY": "test-key"}),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.base = serve(s.TattvaHandler, self)

    def listen(self, audio=b"sound", mime="audio/webm;codecs=opus"):
        req = urllib.request.Request(self.base + "/api/listen", audio, {"Content-Type": mime})
        return json.load(urllib.request.urlopen(req, timeout=5))

    def speak(self, text, headers=None):
        url = self.base + "/api/speak?" + urllib.parse.urlencode({"text": text})
        return urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=5)

    def code(self, call, *args, **kwargs):
        with self.assertRaises(urllib.error.HTTPError) as err:
            call(*args, **kwargs)
        return err.exception.code

    def test_spoken_question_becomes_text(self):
        self.assertEqual(self.listen(), {"text": "नादानुसंधान क्या है?"})
        path, headers, body = FakeSarvam.calls[0]
        self.assertEqual(path, "/speech-to-text")
        self.assertEqual({k.lower(): v for k, v in headers.items()}["api-subscription-key"], "test-key")
        self.assertIn(b"saaras:v4", body)
        self.assertIn("दृष्टियोग".encode(), body)  # Santmat terms go along as hints
        self.assertIn(b"\r\n\r\nsound\r\n", body)

    def test_silence_is_reported_not_searched(self):
        FakeSarvam.transcript = "  "
        self.assertEqual(self.code(self.listen), 422)

    def test_refuses_what_is_not_a_short_recording(self):
        self.assertEqual(self.code(self.listen, mime="text/html"), 415)
        with mock.patch.object(sarvam, "MAX_AUDIO", 3):
            self.assertEqual(self.code(self.listen), 413)
        self.assertEqual(FakeSarvam.calls, [])

    def test_reads_text_aloud(self):
        res = self.speak("मन को रोकें [2]।")
        self.assertEqual((res.read(), res.headers["Content-Type"]), (b"mp3-bytes", "audio/mpeg"))
        sent = json.loads(FakeSarvam.calls[0][2])
        self.assertEqual((sent["text"], sent["language_code"]), ("मन को रोकें ।", "hi-IN"))
        self.assertEqual(sent["model"], "bulbul:v4-flash")

    def test_english_text_is_read_as_english(self):
        self.speak("The mind").read()
        self.assertEqual(json.loads(FakeSarvam.calls[0][2])["language_code"], "en-IN")

    def test_verse_numbers_are_not_read_out(self):
        self.assertEqual(sarvam.speakable("उल्टा माहिं समाइ ।।1।।\nघेरि घेरि ।। 12 ।।"), "उल्टा माहिं समाइ ।\nघेरि घेरि ।")

    def test_refuses_empty_or_very_long_text(self):
        self.assertEqual(self.code(self.speak, " [1] "), 400)
        self.assertEqual(self.code(self.speak, "क" * (sarvam.MAX_TEXT + 1)), 413)
        self.assertEqual(FakeSarvam.calls, [])

    def test_other_websites_cannot_spend_credits(self):
        self.assertEqual(self.code(self.speak, "मन", {"Sec-Fetch-Site": "cross-site"}), 403)
        with mock.patch.object(s, "CORS_ORIGINS", {"https://me.github.io"}):
            res = self.speak("मन", {"Sec-Fetch-Site": "cross-site", "Origin": "https://me.github.io"})
        self.assertEqual(res.headers["Access-Control-Allow-Origin"], "https://me.github.io")

    def test_sarvam_failure_is_explained(self):
        FakeSarvam.status = 402
        with self.assertRaises(urllib.error.HTTPError) as err:
            self.listen()
        self.assertEqual(err.exception.code, 502)
        self.assertIn("credits", json.load(err.exception)["detail"])

    def test_without_a_key_voice_is_off(self):
        with mock.patch.dict(os.environ):
            del os.environ["SARVAM_API_KEY"]
            self.assertFalse(sarvam.ready())
            self.assertEqual(self.code(self.listen), 503)
            self.assertEqual(self.code(self.speak, "मन"), 503)


if __name__ == "__main__":
    unittest.main()
