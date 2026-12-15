"""Re-tokenizing an existing database must not lose records or embeddings."""

import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "scripts"))


class RebuildFtsTest(unittest.TestCase):
    def test_retokenizes_index_and_keeps_embeddings(self):
        from rebuild_fts import rebuild_fts

        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "t.db"
            conn = sqlite3.connect(str(db))
            conn.executescript(
                """
                CREATE VIRTUAL TABLE records_fts USING fts5(
                    record_id UNINDEXED, book_title, author, commentator, search_text,
                    tokenize = 'unicode61 remove_diacritics 0');
                INSERT INTO records_fts VALUES ('r1', 'पुस्तक', '', '', 'सत्संग की महिमा');
                CREATE TABLE records (verse_text TEXT, commentary TEXT);
                INSERT INTO records VALUES ('', 'महिमा महिमा');
                CREATE TABLE embeddings (record_id TEXT PRIMARY KEY, vec BLOB NOT NULL);
                INSERT INTO embeddings VALUES ('r1', x'0000803f');
                """
            )
            conn.commit()
            conn.close()

            self.assertEqual(rebuild_fts(db), 1)

            conn = sqlite3.connect(str(db))
            count = lambda term: conn.execute(
                "SELECT COUNT(*) FROM records_fts WHERE records_fts MATCH ?", (term,)
            ).fetchone()[0]
            self.assertEqual(count("महिमा"), 1)
            self.assertEqual(count("मह"), 0)
            self.assertEqual(
                conn.execute("SELECT word FROM translit").fetchall(), [("महिमा",)]
            )
            self.assertEqual(
                conn.execute("SELECT record_id, hex(vec) FROM embeddings").fetchall(),
                [("r1", "0000803F")],
            )
            conn.close()


if __name__ == "__main__":
    unittest.main()
