"""The FTS5 index must treat a Devanagari word as one token, matras included."""

import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "scripts"))

import build_sqlite_index  # noqa: E402

TEXT = "सत्संग की महिमा और दृष्टियोग। नादानुसंधान॥"


def record(record_id: str, text: str) -> dict:
    fields = (
        "work_group_id book_title tradition author commentator translator edition "
        "language record_type section hymn_number title parent_discourse_id "
        "chunk_index verse_text source_file source_file_hash"
    ).split()
    r = {k: "" for k in fields}
    r.update(
        record_id=record_id,
        book_id="b",
        status="primary",
        commentary=text,
        glossary={},
        printed_pages=[],
        pdf_pages=[],
    )
    return r


def build(tmp: Path, text: str = TEXT) -> Path:
    records = tmp / "all_records.jsonl"
    records.write_text(json.dumps(record("r1", text), ensure_ascii=False) + "\n", encoding="utf-8")
    db = tmp / "t.db"
    with mock.patch.multiple(
        build_sqlite_index, RECORDS_PATH=records, GLOSSARY_PATH=tmp / "none.json", DB_PATH=db
    ):
        build_sqlite_index.main()
    return db


def matches(db: Path, term: str) -> int:
    conn = sqlite3.connect(str(db))
    try:
        return conn.execute(
            "SELECT COUNT(*) FROM records_fts WHERE records_fts MATCH ?", (f'"{term}"',)
        ).fetchone()[0]
    finally:
        conn.close()


class BuildIndexTokenizerTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.db = build(Path(self._tmp.name))

    def test_whole_words_match(self):
        for word in ("सत्संग", "महिमा", "दृष्टियोग", "नादानुसंधान"):
            self.assertEqual(matches(self.db, word), 1, word)

    def test_word_fragments_do_not_match(self):
        # "मह" is only the text before the matra in "महिमा"; it is not a word here.
        for fragment in ("मह", "सत", "द"):
            self.assertEqual(matches(self.db, fragment), 0, fragment)


if __name__ == "__main__":
    unittest.main()
