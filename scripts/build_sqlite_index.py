#!/usr/bin/env python3
"""
Build Portable SQLite + FTS5 Index (tattva.db) for Mi A2 & Desktop
------------------------------------------------------------------
Creates a single self-contained SQLite database containing:
- `records`: Full canonical hymn & prose records
- `records_fts`: FTS5 full-text index with Devanagari-normalized tokens
- `glossary`: Shabdarth term lexicon for deterministic query expansion
"""

import json
import re
import sqlite3
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from server import translit  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent.parent
RECORDS_PATH = BASE_DIR / "structured_records" / "all_records.jsonl"
GLOSSARY_PATH = BASE_DIR / "structured_records" / "glossary_lexicon.json"
DB_PATH = BASE_DIR / "tattva.db"

DANDA_RE = re.compile(r"[।॥,;:!?\"'‘’“”()\[\]—–-]+")


# Devanagari matras and virama are Unicode marks (M*). unicode61 treats marks as
# separators unless they are listed, which split words such as "महिमा" into "मह" + "म".
FTS_SCHEMA = """
CREATE VIRTUAL TABLE records_fts USING fts5(
    record_id UNINDEXED,
    book_title,
    author,
    commentator,
    search_text,
    tokenize = "unicode61 remove_diacritics 0 categories 'L* N* Co M*'"
);
"""


def normalize_for_fts(text: str) -> str:
    t = unicodedata.normalize("NFC", text or "")
    t = DANDA_RE.sub(" ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def main():
    if DB_PATH.exists():
        DB_PATH.unlink()

    conn = sqlite3.connect(str(DB_PATH))
    cur = conn.cursor()

    cur.executescript(
        """
        PRAGMA journal_mode = WAL;
        PRAGMA synchronous = NORMAL;

        CREATE TABLE records (
            record_id TEXT PRIMARY KEY,
            book_id TEXT NOT NULL,
            work_group_id TEXT,
            book_title TEXT,
            tradition TEXT,
            author TEXT,
            commentator TEXT,
            translator TEXT,
            edition TEXT,
            status TEXT,
            language TEXT,
            record_type TEXT,
            section TEXT,
            hymn_number TEXT,
            title TEXT,
            parent_discourse_id TEXT,
            chunk_index INTEGER,
            verse_text TEXT,
            glossary_json TEXT,
            commentary TEXT,
            printed_pages_json TEXT,
            pdf_pages_json TEXT,
            source_file TEXT,
            source_file_hash TEXT
        );

        CREATE INDEX idx_records_book ON records(book_id);
        CREATE INDEX idx_records_status ON records(status);
        CREATE INDEX idx_records_commentator ON records(commentator);

        CREATE TABLE glossary (
            term TEXT PRIMARY KEY,
            meanings_json TEXT
        );

        CREATE TABLE vector_meta (
            key TEXT PRIMARY KEY,
            value TEXT
        );
        """
    )
    cur.executescript(FTS_SCHEMA)

    count = 0
    seen_ids = set()
    with open(RECORDS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            rid = r["record_id"]
            if rid in seen_ids:
                continue
            seen_ids.add(rid)
            cur.execute(
                """
                INSERT INTO records VALUES (
                    ?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?
                )
                """,
                (
                    rid,
                    r["book_id"],
                    r["work_group_id"],
                    r["book_title"],
                    r["tradition"],
                    r["author"],
                    r["commentator"],
                    r["translator"],
                    r["edition"],
                    r["status"],
                    r["language"],
                    r["record_type"],
                    r["section"],
                    r["hymn_number"],
                    r["title"],
                    r["parent_discourse_id"],
                    r["chunk_index"],
                    r["verse_text"],
                    json.dumps(r["glossary"], ensure_ascii=False),
                    r["commentary"],
                    json.dumps(r["printed_pages"], ensure_ascii=False),
                    json.dumps(r["pdf_pages"], ensure_ascii=False),
                    r["source_file"],
                    r["source_file_hash"],
                ),
            )
            combined = " ".join(
                filter(
                    None,
                    [
                        r["book_title"],
                        r["hymn_number"] or "",
                        r["verse_text"],
                        " ".join(r["glossary"].keys()),
                        r["commentary"],
                    ],
                )
            )
            cur.execute(
                "INSERT INTO records_fts VALUES (?,?,?,?,?)",
                (
                    rid,
                    normalize_for_fts(r["book_title"]),
                    normalize_for_fts(r["author"]),
                    normalize_for_fts(r["commentator"]),
                    normalize_for_fts(combined),
                ),
            )
            count += 1

    if GLOSSARY_PATH.exists():
        gloss = json.loads(GLOSSARY_PATH.read_text(encoding="utf-8"))
        for term, meanings in gloss.items():
            cur.execute(
                "INSERT OR REPLACE INTO glossary VALUES (?,?)",
                (term, json.dumps(meanings, ensure_ascii=False)),
            )

    translit.build_table(
        conn,
        (" ".join(row) for row in conn.execute("SELECT book_title, verse_text, commentary FROM records")),
    )
    conn.commit()
    conn.close()
    size_mb = DB_PATH.stat().st_size / (1024 * 1024)
    print(f"Built {DB_PATH} ({size_mb:.2f} MB) with {count} records.")


if __name__ == "__main__":
    main()
