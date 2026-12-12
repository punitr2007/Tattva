#!/usr/bin/env python3
"""
30-Query Embedding Ablation & SQLiteVectorStore Builder
-------------------------------------------------------
Compares sentence-transformers models (e.g. rahul27474/hinglish-embed-small,
intfloat/multilingual-e5-small, BAAI/bge-m3) against the FTS5 baseline on
eval/santmat_30_queries.json. Optionally populates tattva.db `embeddings`.

Usage (on laptop with sentence-transformers installed):
  python3 scripts/ablate_embeddings.py --model rahul27474/hinglish-embed-small
  python3 scripts/ablate_embeddings.py --model BAAI/bge-m3 --write-db
"""

import argparse
import json
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "tattva.db"
QUERIES_PATH = BASE_DIR / "eval" / "santmat_30_queries.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Hugging Face sentence-transformers model ID")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--write-db", action="store_true", help="Write vectors into tattva.db embeddings table")
    parser.add_argument("--max-chars", type=int, default=900)
    args = parser.parse_args()

    try:
        import numpy as np
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print("Install required packages first:\n  pip install sentence-transformers numpy")
        sys.exit(1)

    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT record_id, book_id, book_title, verse_text, commentary FROM records WHERE status='primary'"
    ).fetchall()
    ids = [r["record_id"] for r in rows]
    books = [r["book_id"] for r in rows]
    texts = [
        f"{r['book_title']}: {(r['verse_text'] + ' ' + r['commentary']).strip()[:args.max_chars]}"
        for r in rows
    ]

    print(f"[INFO] Loading {args.model} to encode {len(texts)} primary records...")
    model = SentenceTransformer(args.model)
    prefix_doc = "passage: " if "e5" in args.model.lower() else ""
    prefix_qry = "query: " if "e5" in args.model.lower() else ""

    t0 = time.perf_counter()
    embs = model.encode(
        [prefix_doc + t for t in texts],
        batch_size=args.batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    ).astype(np.float32)
    print(f"[INFO] Encoded {embs.shape} in {time.perf_counter() - t0:.1f}s")

    queries = json.loads(QUERIES_PATH.read_text(encoding="utf-8"))
    q_embs = model.encode(
        [prefix_qry + q["query"] for q in queries],
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    stats = defaultdict(lambda: {"n": 0, "hit5": 0, "hit10": 0, "mrr10": 0.0})
    for idx, q in enumerate(queries):
        sims = embs @ q_embs[idx]
        top_idx = np.argsort(-sims)[:10]
        top_books = [books[i] for i in top_idx]
        expected = set(q["expect_books"])
        rank = next((r + 1 for r, b in enumerate(top_books) if b in expected), None)
        for bucket in ("ALL", q["lang"]):
            s = stats[bucket]
            s["n"] += 1
            if rank is not None and rank <= 5:
                s["hit5"] += 1
            if rank is not None and rank <= 10:
                s["hit10"] += 1
                s["mrr10"] += 1.0 / rank

    print(f"\n=== Ablation Results: {args.model} ===")
    for bucket in ("ALL", "hi", "hinglish", "en"):
        s = stats[bucket]
        if s["n"] == 0:
            continue
        print(
            f"  {bucket:8s} | n={s['n']:2d} | Hit@5={s['hit5']/s['n']:.3f} | "
            f"Hit@10={s['hit10']/s['n']:.3f} | MRR@10={s['mrr10']/s['n']:.3f}"
        )

    if args.write_db:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS vector_meta (key TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE IF NOT EXISTS embeddings (record_id TEXT PRIMARY KEY, vec BLOB NOT NULL);
            DELETE FROM embeddings;
            """
        )
        conn.executemany(
            "INSERT INTO embeddings VALUES (?, ?)",
            [(rid, embs[i].tobytes()) for i, rid in enumerate(ids)],
        )
        conn.executemany(
            "INSERT OR REPLACE INTO vector_meta VALUES (?, ?)",
            [
                ("model_name", args.model),
                ("dim", str(embs.shape[1])),
                ("dtype", "float32"),
            ],
        )
        conn.commit()
        print(f"[OK] Wrote {len(ids)} vectors ({embs.shape[1]}-dim) to {DB_PATH}")

    conn.close()


if __name__ == "__main__":
    main()
