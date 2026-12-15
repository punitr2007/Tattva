"""A Hinglish question finds a Devanagari passage, end to end."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "scripts"))
sys.path.insert(0, str(BASE_DIR / "tests"))

from server import app, stdlib_server  # noqa: E402
from test_fts_tokenizer import build  # noqa: E402


class HinglishRetrievalTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        # The index builder ignores words seen once, so the sentence repeats.
        self.db = build(Path(tmp.name), "चंचलता रोकने का उपाय। चंचलता रोकने का उपाय।")

    def test_both_servers_find_the_passage(self):
        for server, search in (
            (stdlib_server, lambda q: stdlib_server.retrieve(q, top_k=5)),
            (app, lambda q: app.search_records(q, top_k=5)),
        ):
            with mock.patch.object(server, "DB_PATH", self.db), mock.patch.object(
                stdlib_server, "encode_query_onnx", return_value=None
            ):
                hits = search("chanchalta kaise rokein")
            self.assertEqual([h["record_id"] for h in hits], ["r1"], server.__name__)


if __name__ == "__main__":
    unittest.main()
