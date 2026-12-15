#!/usr/bin/env python3
"""
Zero-PyTorch ONNX Embedder
--------------------------
Uses `onnxruntime` + `tokenizers` + `numpy` with `rahul27474/hinglish-embed-small`
(INT8 ONNX, ~36 MB) to split every record in tattva.db into chunks, embed each
chunk into a normalized 384-dim float32 vector and store them in `chunk_vectors`.

Measure the effect with scripts/eval_doubts.py.
"""

import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from server import chunking

DB_PATH = BASE_DIR / "tattva.db"
MODEL_DIR = BASE_DIR / "models" / "hinglish-embed-small"
ONNX_PATH = MODEL_DIR / "onnx" / "model_quantized.onnx"
TOK_PATH = MODEL_DIR / "tokenizer.json"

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


def build_chunks(conn: sqlite3.Connection, encode) -> int:
    """
    (Re)create `chunk_vectors`; `encode` maps a list of texts to one vector each.
    Returns the number of chunks.
    """
    keys, texts = [], []
    for rid, title, verse, commentary in conn.execute(
        "SELECT record_id, book_title, verse_text, commentary FROM records ORDER BY record_id"
    ):
        for seq, chunk in enumerate(chunking.split(chunking.record_text(verse, commentary))):
            keys.append((rid, seq))
            texts.append(f"passage: {title} — {chunk}")
    vectors = encode(texts)
    conn.execute("DROP TABLE IF EXISTS chunk_vectors")
    conn.execute("DROP TABLE IF EXISTS embeddings")
    conn.execute(
        "CREATE TABLE chunk_vectors (record_id TEXT, seq INTEGER, vec BLOB NOT NULL, "
        "PRIMARY KEY (record_id, seq))"
    )
    conn.executemany(
        "INSERT INTO chunk_vectors VALUES (?,?,?)",
        [(rid, seq, np.asarray(v, dtype=np.float32).tobytes()) for (rid, seq), v in zip(keys, vectors)],
    )
    return len(keys)


def main():
    tok, sess = load_embedder()

    def encode(texts):
        # Batching texts of similar length avoids wasted padding.
        order = np.argsort([len(t) for t in texts])
        sorted_vecs = encode_texts(tok, sess, [texts[i] for i in order])
        vecs = np.empty_like(sorted_vecs)
        vecs[order] = sorted_vecs
        return vecs

    conn = sqlite3.connect(str(DB_PATH))
    t0 = time.perf_counter()
    count = build_chunks(conn, encode)
    conn.execute("CREATE TABLE IF NOT EXISTS vector_meta (key TEXT PRIMARY KEY, value TEXT)")
    conn.executemany(
        "INSERT OR REPLACE INTO vector_meta VALUES (?, ?)",
        [
            ("model_name", MODEL_NAME),
            ("dim", "384"),
            ("dtype", "float32"),
            ("count", str(count)),
            ("chunk_chars", str(chunking.CHUNK_CHARS)),
        ],
    )
    conn.commit()
    conn.close()
    print(f"[OK] Wrote {count} chunk vectors to {DB_PATH} in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
