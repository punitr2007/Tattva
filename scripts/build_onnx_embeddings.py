#!/usr/bin/env python3
"""
Zero-PyTorch ONNX Embedder + 30-Query Hybrid Ablation
-----------------------------------------------------
Uses `onnxruntime` + `tokenizers` + `numpy` with `rahul27474/hinglish-embed-small`
(INT8 ONNX, ~36 MB) to:
1. Embed all primary records in tattva.db into 384-dim normalized float32 vectors.
2. Benchmark Dense-only and Hybrid (FTS5 + Dense RRF) on eval/santmat_30_queries.json.
3. Save the embeddings + vector_meta directly into tattva.db.
"""

import json
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from server.stdlib_server import search_records, rrf_fuse

DB_PATH = BASE_DIR / "tattva.db"
MODEL_DIR = BASE_DIR / "models" / "hinglish-embed-small"
ONNX_PATH = MODEL_DIR / "onnx" / "model_quantized.onnx"
TOK_PATH = MODEL_DIR / "tokenizer.json"
QUERIES_PATH = BASE_DIR / "eval" / "santmat_30_queries.json"
REPORT_PATH = BASE_DIR / "eval" / "ablation_hinglish_small_report.json"

MAX_LEN = 256
BATCH_SIZE = 32
MODEL_NAME = "rahul27474/hinglish-embed-small"


def load_embedder():
    tok = Tokenizer.from_file(str(TOK_PATH))
    tok.enable_truncation(max_length=MAX_LEN)
    tok.enable_padding(pad_id=0, pad_token="[PAD]")
    sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    return tok, sess


def encode_texts(tok: Tokenizer, sess: ort.InferenceSession, texts, batch_size=BATCH_SIZE) -> np.ndarray:
    all_vecs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        encs = tok.encode_batch(batch)
        input_ids = np.array([e.ids for e in encs], dtype=np.int64)
        attn_mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
        type_ids = np.zeros_like(input_ids, dtype=np.int64)
        out = sess.run(
            None,
            {"input_ids": input_ids, "attention_mask": attn_mask, "token_type_ids": type_ids},
        )[0]  # (B, L, 384)
        mask_exp = attn_mask[:, :, None].astype(np.float32)
        pooled = (out * mask_exp).sum(axis=1) / np.clip(mask_exp.sum(axis=1), 1e-9, None)
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        normed = (pooled / np.clip(norms, 1e-9, None)).astype(np.float32)
        all_vecs.append(normed)
        if (i // batch_size) % 25 == 0:
            print(f"  encoded {min(i + batch_size, len(texts))}/{len(texts)}")
    return np.vstack(all_vecs)


def eval_mode(name, queries, get_hits_fn):
    stats = defaultdict(lambda: {"n": 0, "hit5": 0, "hit10": 0, "mrr10": 0.0})
    for q in queries:
        hits = get_hits_fn(q)
        top_books = [h["book_id"] for h in hits]
        expected = set(q["expect_books"])
        rank = next((idx + 1 for idx, b in enumerate(top_books) if b in expected), None)
        for bucket in ("ALL", q["lang"]):
            s = stats[bucket]
            s["n"] += 1
            if rank is not None and rank <= 5:
                s["hit5"] += 1
            if rank is not None and rank <= 10:
                s["hit10"] += 1
                s["mrr10"] += 1.0 / rank

    print(f"\n=== {name} ===")
    out = {}
    for bucket in ("ALL", "hi", "hinglish", "en"):
        s = stats[bucket]
        if s["n"] == 0:
            continue
        row = {
            "n": s["n"],
            "hit@5": round(s["hit5"] / s["n"], 3),
            "hit@10": round(s["hit10"] / s["n"], 3),
            "mrr@10": round(s["mrr10"] / s["n"], 3),
        }
        out[bucket] = row
        print(f"  {bucket:8s} | n={row['n']:2d} | Hit@5={row['hit@5']:.3f} | Hit@10={row['hit@10']:.3f} | MRR@10={row['mrr@10']:.3f}")
    return out


def main():
    tok, sess = load_embedder()
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT record_id, book_id, book_title, verse_text, commentary FROM records WHERE status='primary'"
    ).fetchall()
    ids = [r["record_id"] for r in rows]
    books = [r["book_id"] for r in rows]
    texts = [
        f"passage: {r['book_title']} — {(r['verse_text'] + ' ' + r['commentary']).strip()[:700]}"
        for r in rows
    ]

    print(f"[INFO] Encoding {len(texts)} primary records with {MODEL_NAME} (ONNX INT8)...")
    t0 = time.perf_counter()
    embs = encode_texts(tok, sess, texts)
    enc_sec = round(time.perf_counter() - t0, 1)
    print(f"[OK] Encoded {embs.shape} in {enc_sec}s")

    # Write to tattva.db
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
            ("model_name", MODEL_NAME),
            ("dim", str(embs.shape[1])),
            ("dtype", "float32"),
            ("count", str(len(ids))),
        ],
    )
    conn.commit()
    print(f"[OK] Wrote {len(ids)} vectors ({embs.shape[1]}-dim float32) to {DB_PATH}")
    conn.close()

    # Evaluate on 30-query benchmark
    queries = json.loads(QUERIES_PATH.read_text(encoding="utf-8"))
    q_texts = [f"query: {q['query']}" for q in queries]
    q_embs = encode_texts(tok, sess, q_texts, batch_size=30)

    def get_dense(idx):
        sims = embs @ q_embs[idx]
        top_idx = np.argsort(-sims)[:20]
        return [{"record_id": ids[i], "book_id": books[i], "score": float(sims[i])} for i in top_idx]

    q_idx_map = {q["id"]: i for i, q in enumerate(queries)}

    dense_metrics = eval_mode(
        f"Dense Only ({MODEL_NAME})",
        queries,
        lambda q: get_dense(q_idx_map[q["id"]])[:10],
    )
    hybrid_metrics = eval_mode(
        f"Hybrid RRF (FTS5 + {MODEL_NAME})",
        queries,
        lambda q: rrf_fuse(search_records(q["query"], top_k=20), get_dense(q_idx_map[q["id"]]), top_k=10),
    )

    REPORT_PATH.write_text(
        json.dumps(
            {
                "model": MODEL_NAME,
                "records_encoded": len(ids),
                "encode_seconds": enc_sec,
                "dense_metrics": dense_metrics,
                "hybrid_rrf_metrics": hybrid_metrics,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved ablation report to {REPORT_PATH}")


if __name__ == "__main__":
    main()
