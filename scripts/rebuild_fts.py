#!/usr/bin/env python3
"""
Re-tokenize the FTS5 index of an existing tattva.db in place and rebuild the
Hinglish lookup table.

`build_sqlite_index.py` recreates the whole database, which drops the vectors.
This only replaces `records_fts` and `translit`, so nothing has to be re-encoded.

Usage: python3 scripts/rebuild_fts.py [path/to/tattva.db]
"""

import sqlite3
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

from build_sqlite_index import FTS_SCHEMA, translit  # noqa: E402

COLUMNS = "record_id, book_title, author, commentator, search_text"


def rebuild_fts(db_path: Path) -> int:
    """Replace records_fts with the current schema; return the number of rows indexed."""
    conn = sqlite3.connect(str(db_path), isolation_level=None)
    try:
        conn.execute("BEGIN IMMEDIATE")
        rows = conn.execute(f"SELECT {COLUMNS} FROM records_fts").fetchall()
        conn.execute("DROP TABLE records_fts")
        conn.execute(FTS_SCHEMA.strip().rstrip(";"))
        conn.executemany(f"INSERT INTO records_fts ({COLUMNS}) VALUES (?,?,?,?,?)", rows)
        translit.build_table(
            conn, (" ".join(r) for r in conn.execute("SELECT verse_text, commentary FROM records"))
        )
        conn.execute("COMMIT")
        return len(rows)
    except Exception:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else SCRIPTS_DIR.parent / "tattva.db"
    if not target.exists():
        sys.exit(f"No database at {target}")
    print(f"Re-tokenized {rebuild_fts(target)} rows in {target}")
