"""Dense search over chunks: filters, one hit per record, and the passage the LLM sees."""

import json
import sqlite3
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "scripts"))
sys.path.insert(0, str(BASE_DIR / "tests"))

import build_sqlite_index  # noqa: E402
from build_onnx_embeddings import build_chunks  # noqa: E402
from server import stdlib_server as srv  # noqa: E402
from test_fts_tokenizer import record  # noqa: E402

FILLER = "यह साधारण वाक्य है। " * 60
BURIED = "गुप्त निशान यहाँ लिखा है।"


def fake_encode(texts):
    """Two dimensions: does the text hold the buried sentence?"""
    return [[1.0, 0.0] if "निशान" in t else [0.0, 1.0] for t in texts]


class HybridTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        tmp = Path(tmp.name)
        rows = [
            dict(record("long", FILLER + BURIED), book_id="one", commentator="A"),
            dict(record("other", "निशान की बात। निशान फिर।"), book_id="two", commentator="B"),
            dict(record("variant", "निशान पुराना।"), book_id="one", commentator="A", status="variant"),
        ]
        path = tmp / "all_records.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        self.db = tmp / "t.db"
        with mock.patch.multiple(
            build_sqlite_index, RECORDS_PATH=path, GLOSSARY_PATH=tmp / "none.json", DB_PATH=self.db
        ):
            build_sqlite_index.main()
        conn = sqlite3.connect(str(self.db))
        self.n_chunks = build_chunks(conn, fake_encode)
        conn.commit()
        conn.close()
        patch = mock.patch.object(srv, "DB_PATH", self.db)
        patch.start()
        self.addCleanup(patch.stop)

    def ids(self, hits):
        return [h["record_id"] for h in hits]

    def test_long_records_are_split_and_vectors_stored(self):
        self.assertGreater(self.n_chunks, 3)

    def test_vector_search_returns_each_record_once(self):
        self.assertEqual(sorted(self.ids(srv.vector_search([1.0, 0.0], top_k=10))), ["long", "other"])

    def test_vector_search_honours_filters(self):
        for np in (srv.np, None):
            with mock.patch.object(srv, "np", np):
                self.assertEqual(self.ids(srv.vector_search([1.0, 0.0], 10, book_id="two")), ["other"])
                self.assertEqual(self.ids(srv.vector_search([1.0, 0.0], 10, commentator="A")), ["long"])
                self.assertIn("variant", self.ids(srv.vector_search([1.0, 0.0], 10, include_variants=True)))

    def test_retrieve_applies_the_book_filter_to_both_searches(self):
        with mock.patch.object(srv, "encode_query_onnx", return_value=[1.0, 0.0]):
            self.assertEqual(self.ids(srv.retrieve("निशान", top_k=5, book_id="two")), ["other"])

    def test_passage_is_taken_from_where_the_match_is(self):
        for vec, query in (([1.0, 0.0], "कुछ"), (None, "गुप्त निशान")):
            with mock.patch.object(srv, "encode_query_onnx", return_value=vec):
                hits = srv.retrieve(query, top_k=5, book_id="one")
            self.assertIn(BURIED, hits[0]["passage"], (vec, query))
            self.assertLessEqual(len(hits[0]["passage"]), srv.PASSAGE_CHARS)

    def test_llm_is_given_the_passage(self):
        hit = {
            "record_id": "r", "book_title": "", "commentator": "", "printed_pages": [],
            "verse_text": "", "commentary": "आरम्भ", "passage": "बीच का अंश",
        }
        with mock.patch.object(srv.urllib.request, "urlopen", side_effect=OSError("offline")) as call:
            srv.call_llm_synthesis("q", [hit])
        sent = json.loads(call.call_args[0][0].data)["messages"][1]["content"]
        self.assertIn("बीच का अंश", sent)


if __name__ == "__main__":
    unittest.main()
