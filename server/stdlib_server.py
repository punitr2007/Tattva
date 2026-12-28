#!/usr/bin/env python3
"""
Tattva Zero-Dependency HTTP Server (Mi A2 / Termux Ready)
----------------------------------------------------------
Runs on pure Python 3 stdlib (ThreadingHTTPServer + sqlite3 + urllib)
with ~20 MB RAM footprint and zero pip dependencies.
"""

import json
import os
import re
import shutil
import sqlite3
import struct
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional

from server import chunking, sarvam, translit

try:
    import numpy as np  # Optional fast path on Termux (`pkg install python-numpy`)
except ImportError:
    np = None

try:
    import onnxruntime as _ort
    from tokenizers import Tokenizer as _Tokenizer
except ImportError:
    _ort = None
    _Tokenizer = None

ONNX_MODEL_PATH = Path(
    os.environ.get(
        "TATTVA_ONNX_MODEL",
        str(Path(__file__).resolve().parent.parent / "models" / "hinglish-embed-small" / "onnx" / "model_quantized.onnx"),
    )
)
ONNX_TOK_PATH = Path(
    os.environ.get(
        "TATTVA_ONNX_TOKENIZER",
        str(Path(__file__).resolve().parent.parent / "models" / "hinglish-embed-small" / "tokenizer.json"),
    )
)
_EMBED_CACHE = {"loaded": False, "tok": None, "sess": None}


def encode_query_onnx(query: str) -> Optional[List[float]]:
    """Lazy-load INT8 ONNX query embedder if available; return None otherwise."""
    if np is None or _ort is None or _Tokenizer is None:
        return None
    if not _EMBED_CACHE["loaded"]:
        _EMBED_CACHE["loaded"] = True
        if ONNX_MODEL_PATH.exists() and ONNX_TOK_PATH.exists():
            try:
                tok = _Tokenizer.from_file(str(ONNX_TOK_PATH))
                tok.enable_truncation(max_length=256)
                tok.enable_padding(pad_id=0, pad_token="[PAD]")
                sess = _ort.InferenceSession(str(ONNX_MODEL_PATH), providers=["CPUExecutionProvider"])
                _EMBED_CACHE["tok"] = tok
                _EMBED_CACHE["sess"] = sess
            except Exception as exc:
                print(f"[WARN] Failed to load ONNX query embedder: {exc}")
    tok, sess = _EMBED_CACHE["tok"], _EMBED_CACHE["sess"]
    if tok is None or sess is None:
        return None
    enc = tok.encode(f"query: {query}")
    input_ids = np.array([enc.ids], dtype=np.int64)
    attn_mask = np.array([enc.attention_mask], dtype=np.int64)
    type_ids = np.zeros_like(input_ids, dtype=np.int64)
    out = sess.run(None, {"input_ids": input_ids, "attention_mask": attn_mask, "token_type_ids": type_ids})[0]
    mask_exp = attn_mask[:, :, None].astype(np.float32)
    pooled = (out * mask_exp).sum(axis=1) / np.clip(mask_exp.sum(axis=1), 1e-9, None)
    norm = float(np.linalg.norm(pooled))
    if norm > 1e-9:
        pooled = pooled / norm
    return pooled[0].astype(np.float32).tolist()

BASE_DIR = Path(__file__).resolve().parent.parent


def load_dotenv(env_path: Path):
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


load_dotenv(BASE_DIR / ".env")

DB_PATH = Path(os.environ.get("TATTVA_DB_PATH", str(BASE_DIR / "tattva.db")))
LLM_BASE_URL = os.environ.get("TATTVA_LLM_URL", "http://127.0.0.1:8090/v1")
LLM_API_KEY = os.environ.get("TATTVA_LLM_KEY", "local")
LLM_MODEL = os.environ.get("TATTVA_LLM_MODEL", "local-model")
TUNNEL_URL_FILE = BASE_DIR / "current_tunnel_url.txt"
STATIC_DIR = Path(__file__).resolve().parent / "static"

# Web addresses allowed to call this server from a browser page, for example
# "https://you.github.io" when the screen is hosted on GitHub Pages. "*" allows all.
CORS_ORIGINS = {o.strip().rstrip("/") for o in os.environ.get("TATTVA_CORS_ORIGINS", "").split(",") if o.strip()}

STATIC_TYPES = {".woff2": "font/woff2", ".css": "text/css; charset=utf-8", ".txt": "text/plain; charset=utf-8"}

# Characters of each passage given to the LLM.
PASSAGE_CHARS = int(os.environ.get("TATTVA_PASSAGE_CHARS", "1200"))

TOKEN_RE = re.compile(r"[\u0900-\u097fA-Za-z0-9]+")

HINGLISH_MAP = {
    "nadanusandhan": ["नादानुसंधान", "नाद"],
    "naad": ["नाद", "शब्द"],
    "shabd": ["शब्द", "शब्दावली"],
    "shabda": ["शब्द"],
    "surat": ["सुरत", "सुरति"],
    "surati": ["सुरति", "सुरत"],
    "dhyan": ["ध्यान", "ध्यानाभ्यास"],
    "meditation": ["ध्यान", "समाधि"],
    "bindu": ["विन्दु", "बिन्दु", "ज्योतिर्विन्दु"],
    "drishti": ["दृष्टि", "दृष्टियोग"],
    "manas": ["मानस"],
    "jap": ["जप"],
    "bhakti": ["भक्ति"],
    "ishwar": ["ईश्वर", "परमात्मा"],
    "god": ["ईश्वर", "परमात्मा"],
    "parmatma": ["परमात्मा", "ईश्वर"],
    "moksha": ["मोक्ष", "मुक्ति", "liberation"],
    "liberation": ["मोक्ष", "liberation"],
    "satsang": ["सत्संग", "सतसंग"],
    "guru": ["गुरु", "सद्गुरु"],
    "sadguru": ["सद्गुरु", "गुरु"],
    "kabir": ["कबीर"],
    "mehi": ["मेहीं", "मेँहीँ"],
    "menhi": ["मेहीं", "मेँहीँ"],
    "santmat": ["संतमत", "सन्तमत"],
    "sant": ["संत", "सन्त"],
    "yoga": ["योग"],
    "yog": ["योग"],
    "pranayam": ["प्राणायाम"],
    "shanti": ["शांति", "शान्ति"],
    "atma": ["आत्मा", "जीव"],
    "soul": ["आत्मा", "जीव"],
}

STOPWORDS = {
    "what", "is", "the", "of", "in", "to", "a", "an", "and", "or", "for",
    "how", "why", "who", "does", "do", "say", "says", "about", "according",
    "kya", "hai", "hain", "aur", "ka", "ki", "ke", "me", "mein", "se", "ko",
    "par", "bina", "nahi", "nahin", "so", "ye", "woh", "ho", "tha", "thi", "the",
    "क्या", "है", "हैं", "का", "की", "के", "में", "से", "को", "और", "पर",
    "कैसे", "किस", "ने", "या", "हों", "था", "थी", "थे",
}


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def row_to_dict(row: sqlite3.Row, score: Optional[float] = None) -> Dict:
    d = {
        "record_id": row["record_id"],
        "book_id": row["book_id"],
        "book_title": row["book_title"],
        "author": row["author"],
        "commentator": row["commentator"],
        "record_type": row["record_type"],
        "hymn_number": row["hymn_number"],
        "parent_discourse_id": row["parent_discourse_id"],
        "chunk_index": row["chunk_index"],
        "verse_text": row["verse_text"],
        "glossary": json.loads(row["glossary_json"] or "{}"),
        "commentary": row["commentary"],
        "printed_pages": json.loads(row["printed_pages_json"] or "[]"),
        "pdf_pages": json.loads(row["pdf_pages_json"] or "[]"),
        "source_file": row["source_file"],
    }
    if score is not None:
        d["score"] = round(float(score), 4)
    return d


def expand_query_tokens(conn: sqlite3.Connection, query: str) -> List[str]:
    raw_tokens = TOKEN_RE.findall(query)
    tokens = [t for t in raw_tokens if t.lower() not in STOPWORDS] or raw_tokens
    expanded: List[str] = []

    def add_tok(t: str):
        if t and t not in expanded:
            expanded.append(t)

    converted = translit.transliterate(conn, query)[1]

    for tok in tokens:
        mapped = HINGLISH_MAP.get(tok.lower())
        if mapped:
            for m_tok in mapped:
                add_tok(m_tok)
        elif tok.lower() in converted:
            if tok.lower() not in translit.FUNCTION_WORDS:
                for word in converted[tok.lower()]:
                    if word not in STOPWORDS:
                        add_tok(word)
        elif not (converted and tok.lower() in translit.FUNCTION_WORDS):
            add_tok(tok)

    for tok in list(expanded)[:6]:
        row = conn.execute("SELECT meanings_json FROM glossary WHERE term = ?", (tok,)).fetchone()
        if row:
            for m in json.loads(row["meanings_json"])[:2]:
                for mt in TOKEN_RE.findall(m)[:2]:
                    if mt.lower() not in STOPWORDS:
                        add_tok(mt)
    return expanded


def search_records(
    query: str,
    top_k: int = 5,
    book_id: Optional[str] = None,
    commentator: Optional[str] = None,
    include_variants: bool = False,
) -> List[Dict]:
    conn = get_conn()
    try:
        tokens = expand_query_tokens(conn, query)
        if not tokens:
            return []
        fts_expr = " OR ".join(f'"{t}"' for t in tokens[:14])
        where_clauses = ["records_fts MATCH ?"]
        params: List = [fts_expr]
        if not include_variants:
            where_clauses.append("r.status = 'primary'")
        if book_id:
            where_clauses.append("r.book_id = ?")
            params.append(book_id)
        if commentator:
            where_clauses.append("r.commentator = ?")
            params.append(commentator)
        params.append(top_k)
        sql = f"""
            SELECT r.*, bm25(records_fts) AS score
            FROM records_fts
            JOIN records r ON r.record_id = records_fts.record_id
            WHERE {' AND '.join(where_clauses)}
            ORDER BY score
            LIMIT ?
        """
        rows = conn.execute(sql, params).fetchall()
        return [row_to_dict(row, row["score"]) for row in rows]
    finally:
        conn.close()


def vector_search(
    query_vec: List[float],
    top_k: int = 10,
    book_id: Optional[str] = None,
    commentator: Optional[str] = None,
    include_variants: bool = False,
) -> List[Dict]:
    """
    Cosine search over chunk vectors, with no C extension needed. Each record
    appears once, scored by its best chunk, whose position is returned as "chunk".
    """
    conn = get_conn()
    try:
        if not conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='chunk_vectors'"
        ).fetchone():
            return []
        where_clauses, params = [], []
        if not include_variants:
            where_clauses.append("r.status = 'primary'")
        if book_id:
            where_clauses.append("r.book_id = ?")
            params.append(book_id)
        if commentator:
            where_clauses.append("r.commentator = ?")
            params.append(commentator)
        where = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
        rows = conn.execute(
            f"""SELECT v.record_id, v.seq, v.vec FROM chunk_vectors v
                JOIN records r ON r.record_id = v.record_id {where}""",
            params,
        ).fetchall()
        if not rows:
            return []

        dim = len(query_vec)
        if np is not None:
            q = np.asarray(query_vec, dtype=np.float32)
            mat = np.frombuffer(b"".join(r["vec"] for r in rows), dtype=np.float32).reshape(len(rows), dim)
            sims = mat @ q
            order = ((float(sims[i]), rows[i]) for i in np.argsort(-sims))
        else:
            unpack = struct.Struct(f"{dim}f").unpack
            order = sorted(
                ((sum(a * b for a, b in zip(query_vec, unpack(r["vec"]))), r) for r in rows),
                key=lambda x: x[0],
                reverse=True,
            )

        best: Dict[str, tuple] = {}
        for sim, row in order:
            best.setdefault(row["record_id"], (sim, row["seq"]))
            if len(best) == top_k:
                break

        results = []
        for rid, (sim, seq) in best.items():
            rec = conn.execute("SELECT * FROM records WHERE record_id = ?", (rid,)).fetchone()
            results.append(dict(row_to_dict(rec, sim), chunk=seq))
        return results
    finally:
        conn.close()


def commentator_counts(conn: sqlite3.Connection) -> List[list]:
    """[name, primary passages] per commentator, largest first."""
    return [list(r) for r in conn.execute(
        "SELECT commentator, COUNT(*) AS n FROM records "
        "WHERE status = 'primary' AND commentator IS NOT NULL GROUP BY commentator ORDER BY n DESC, commentator"
    )]


def rrf_fuse(fts_hits: List[Dict], vec_hits: List[Dict], top_k: int = 5, k: int = 60) -> List[Dict]:
    """Reciprocal Rank Fusion combining FTS5 and dense vector rankings."""
    if not vec_hits:
        return fts_hits[:top_k]
    scores: Dict[str, float] = {}
    by_id: Dict[str, Dict] = {}
    for rank, h in enumerate(fts_hits):
        rid = h["record_id"]
        by_id[rid] = h
        scores[rid] = scores.get(rid, 0.0) + 1.0 / (k + rank + 1)
    for rank, h in enumerate(vec_hits):
        rid = h["record_id"]
        by_id.setdefault(rid, h)
        if "chunk" in h:
            by_id[rid]["chunk"] = h["chunk"]
        scores[rid] = scores.get(rid, 0.0) + 1.0 / (k + rank + 1)
    ordered = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return [by_id[rid] for rid, _ in ordered]


def retrieve(
    query: str,
    top_k: int = 5,
    book_id: Optional[str] = None,
    commentator: Optional[str] = None,
    include_variants: bool = False,
    query_vec: Optional[List[float]] = None,
) -> List[Dict]:
    """Hybrid search; keyword-only when no query embedder is available."""
    conn = get_conn()
    try:
        # The embedder matches Devanagari far better than romanized Hindi.
        embed_text = translit.transliterate(conn, query)[0]
    finally:
        conn.close()
    q_vec = query_vec or encode_query_onnx(embed_text)
    fts_hits = search_records(
        query=query,
        top_k=top_k * 2 if q_vec else top_k,
        book_id=book_id,
        commentator=commentator,
        include_variants=include_variants,
    )
    vec_hits = (
        vector_search(q_vec, top_k * 2, book_id, commentator, include_variants) if q_vec else []
    )
    hits = rrf_fuse(fts_hits, vec_hits, top_k=top_k)
    attach_passages(query, hits)
    return hits


def attach_passages(query: str, hits: List[Dict]) -> None:
    """Set each hit's "passage": the part of its record that answers to the query."""
    conn = get_conn()
    try:
        terms = expand_query_tokens(conn, query)
    finally:
        conn.close()
    for h in hits:
        chunks = chunking.split(chunking.record_text(h["verse_text"], h["commentary"]))
        if not chunks:
            h["passage"] = ""
            continue
        index = h["chunk"] if "chunk" in h else chunking.best_match(chunks, terms)
        # A database embedded with another chunk size could point past the end.
        h["passage"] = chunking.window(chunks, min(index, len(chunks) - 1), PASSAGE_CHARS)


LLM_TIMEOUT = float(os.environ.get("TATTVA_LLM_TIMEOUT", "180"))
LLM_MAX_TOKENS = int(os.environ.get("TATTVA_LLM_MAX_TOKENS", "700"))
# "none" for models that think by default (sarvam-105b): thinking uses up the token limit.
LLM_REASONING = os.environ.get("TATTVA_LLM_REASONING", "")
# Hindi costs about one token per character and a half, so the model gets fewer,
# shorter passages than the screen shows: the screen still shows the full matching part.
LLM_PASSAGES = int(os.environ.get("TATTVA_LLM_PASSAGES", "4"))
LLM_CHARS = int(os.environ.get("TATTVA_LLM_CHARS", "700"))

LLM_SYSTEM = (
    "You are Tattva, a careful reader of Santmat books. Answer the question using ONLY the numbered passages. "
    "Add nothing from outside them and never put invented words in a book's mouth. "
    "After each statement write the number of the passage it comes from, like [1]. "
    "If the passages do not answer the question, say so in one sentence. "
    "Answer in at most 120 words, in Hindi (Devanagari) unless the question is in English."
)


def _cut(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    cut = text[:limit]
    return (cut.rsplit(" ", 1)[0] if " " in cut[limit // 2:] else cut).rstrip()


def llm_messages(query: str, hits: List[Dict]):
    """Chat messages for the model, and the hits it was given, numbered from 1."""
    used = hits[:LLM_PASSAGES]
    blocks = []
    for n, h in enumerate(used, 1):
        text = h.get("passage") or (h["verse_text"] + "\n" + h["commentary"]).strip()
        blocks.append(f"[{n}] {h['book_title']}, p. {', '.join(h['printed_pages'][:2])}\n{_cut(text, LLM_CHARS)}")
    user = f"Question: {query}\n\nPassages:\n\n" + "\n\n".join(blocks)
    return [{"role": "system", "content": LLM_SYSTEM}, {"role": "user", "content": user}], used


def parse_answer(content: str, used: List[Dict]):
    """The answer text without any thinking block, and the records its [n] marks point to."""
    text = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()
    cited: List[str] = []
    for n in (int(m) for m in re.findall(r"\[(\d{1,2})\]", text)):
        if 1 <= n <= len(used) and used[n - 1]["record_id"] not in cited:
            cited.append(used[n - 1]["record_id"])
    # Some models repeat every mark in a row at the end.
    body = re.sub(r"\n\s*(\[\d{1,2}\][\s,]*)+$", "", text)
    return (body if "[" in body else text), cited


def call_llm_synthesis(query: str, hits: List[Dict]) -> Dict:
    if not hits:
        return {"explanation": "No matching passages found in the library.", "cited_ids": [], "sources": []}
    messages, used = llm_messages(query, hits)
    sources = [h["record_id"] for h in used]
    offline = {
        "explanation": None,
        "cited_ids": [h["record_id"] for h in hits],
        "sources": sources,
        "llm_offline": True,
    }
    payload = json.dumps({
        "model": LLM_MODEL,
        "temperature": 0.1,
        "max_tokens": LLM_MAX_TOKENS,
        "messages": messages,
        **({"reasoning_effort": LLM_REASONING} if LLM_REASONING else {}),
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{LLM_BASE_URL.rstrip('/')}/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {LLM_API_KEY}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=LLM_TIMEOUT) as resp:
            content = json.loads(resp.read().decode("utf-8"))["choices"][0]["message"]["content"]
    except Exception as exc:
        print(f"[WARN] Local AI failed: {exc}")
        return offline
    text, cited = parse_answer(content or "", used)
    if not text:
        return offline
    return {"explanation": text, "cited_ids": cited, "sources": sources}


def allowed_origin(headers) -> Optional[str]:
    origin = headers.get("Origin", "").rstrip("/")
    return origin if origin and ("*" in CORS_ORIGINS or origin in CORS_ORIGINS) else None


def from_other_website(headers) -> bool:
    """True when a page we do not know embeds an address here, which could spend Sarvam credits."""
    return headers.get("Sec-Fetch-Site") == "cross-site" and not allowed_origin(headers)


class TattvaHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        print(f"[HTTP] {self.address_string()} - {(format % args)[:200]}")

    def send_cors(self):
        origin = allowed_origin(self.headers)
        if origin:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")

    def do_OPTIONS(self):
        """Answer a browser's permission check before it sends a cross-site POST."""
        self.send_response(204)
        if allowed_origin(self.headers):
            self.send_cors()
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Max-Age", "600")
            # Chrome asks this before a public page may reach a server on the local network.
            if self.headers.get("Access-Control-Request-Private-Network") == "true":
                self.send_header("Access-Control-Allow-Private-Network", "true")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def send_json(self, obj, status=200):
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_cors()
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path == "/":
            raw = (STATIC_DIR / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        elif path.startswith("/static/"):
            root = STATIC_DIR.resolve()
            target = (root / urllib.parse.unquote(path[len("/static/"):])).resolve()
            if not (target.is_relative_to(root) and target.is_file()):
                self.send_json({"detail": "Not found"}, 404)
                return
            raw = target.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", STATIC_TYPES.get(target.suffix, "application/octet-stream"))
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "max-age=86400")
            self.send_cors()
            self.end_headers()
            self.wfile.write(raw)
        elif path == "/api/health":
            conn = get_conn()
            try:
                total = conn.execute("SELECT COUNT(*) FROM records").fetchone()[0]
                gloss = conn.execute("SELECT COUNT(*) FROM glossary").fetchone()[0]
                vec_count = 0
                vec_model = None
                if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='chunk_vectors'").fetchone():
                    vec_count = conn.execute("SELECT COUNT(*) FROM chunk_vectors").fetchone()[0]
                if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='vector_meta'").fetchone():
                    row = conn.execute("SELECT value FROM vector_meta WHERE key='model_name'").fetchone()
                    vec_model = row[0] if row else None
            finally:
                conn.close()
            t_url = TUNNEL_URL_FILE.read_text(encoding="utf-8").strip() if TUNNEL_URL_FILE.exists() else None
            self.send_json({
                "status": "ok",
                "total_records": total,
                "glossary_terms": gloss,
                "vector_count": vec_count,
                "vector_model": vec_model,
                "numpy_accel": np is not None,
                "hybrid_query_ready": (
                    np is not None and _ort is not None and _Tokenizer is not None
                    and ONNX_MODEL_PATH.exists() and ONNX_TOK_PATH.exists()
                ),
                "llm_url": LLM_BASE_URL,
                "tunnel_url": t_url,
                "voice": sarvam.ready(),
            })
        elif path == "/api/filters":
            conn = get_conn()
            try:
                books = [dict(r) for r in conn.execute("SELECT DISTINCT book_id, book_title FROM records WHERE status='primary' ORDER BY book_title").fetchall()]
                comms = [r[0] for r in conn.execute("SELECT DISTINCT commentator FROM records WHERE commentator IS NOT NULL ORDER BY commentator").fetchall()]
                total = conn.execute("SELECT COUNT(*) FROM records").fetchone()[0]
                counts = commentator_counts(conn)
            finally:
                conn.close()
            self.send_json({"total_records": total, "books": books, "commentators": comms, "commentator_counts": counts})
        elif path.startswith("/api/context/"):
            rid = urllib.parse.unquote(path[len("/api/context/"):])
            window = int(qs.get("window", ["1"])[0])
            conn = get_conn()
            try:
                cur_row = conn.execute("SELECT rowid, * FROM records WHERE record_id = ?", (rid,)).fetchone()
                if not cur_row:
                    self.send_json({"detail": "Record not found"}, 404)
                    return
                rows = conn.execute(
                    "SELECT rowid, * FROM records WHERE book_id = ? AND rowid BETWEEN ? AND ? ORDER BY rowid",
                    (cur_row["book_id"], cur_row["rowid"] - window, cur_row["rowid"] + window),
                ).fetchall()
                self.send_json({"target_id": rid, "neighbors": [row_to_dict(r) for r in rows]})
            finally:
                conn.close()
        elif path == "/api/speak":
            if from_other_website(self.headers):
                self.send_json({"detail": "This website may not use the voice of this server."}, 403)
                return
            try:
                audio = sarvam.speak(qs.get("text", [""])[0])
            except sarvam.SpeechError as exc:
                self.send_json({"detail": exc.detail}, exc.status)
                return
            self.send_response(200)
            self.send_header("Content-Type", "audio/mpeg")
            self.send_header("Cache-Control", "private, max-age=3600")
            self.send_cors()
            self.end_headers()
            with audio:
                try:
                    shutil.copyfileobj(audio, self.wfile, 8192)
                except ConnectionError:
                    pass  # the listener pressed Stop
        elif path == "/api/glossary":
            q = (qs.get("q", [""])[0]).strip()
            conn = get_conn()
            try:
                rows = conn.execute("SELECT term, meanings_json FROM glossary WHERE term LIKE ? LIMIT 20", (f"%{q}%",)).fetchall()
                self.send_json([{"term": r["term"], "meanings": json.loads(r["meanings_json"])} for r in rows])
            finally:
                conn.close()
        else:
            self.send_json({"detail": "Not found"}, 404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        if self.path == "/api/listen":
            try:
                # One byte over the limit is enough for transcribe() to refuse it.
                audio = self.rfile.read(min(length, sarvam.MAX_AUDIO + 1))
                self.send_json({"text": sarvam.transcribe(audio, self.headers.get("Content-Type", ""))})
            except sarvam.SpeechError as exc:
                self.send_json({"detail": exc.detail}, exc.status)
            return
        if self.path != "/api/query":
            self.send_json({"detail": "Not found"}, 404)
            return
        req = json.loads(self.rfile.read(length).decode("utf-8"))
        top_k = int(req.get("top_k", 5))
        hits = retrieve(
            req.get("query", ""),
            top_k=top_k,
            book_id=req.get("book_id") or None,
            commentator=req.get("commentator") or None,
            include_variants=bool(req.get("include_variants", False)),
            query_vec=req.get("query_vec"),
        )
        if not hits:
            self.send_json({
                "query": req.get("query", ""),
                "refused": True,
                "ai_explanation": (
                    "No matching passages were found in the indexed Santmat scriptures for this question. "
                    "Tattva only answers from verified library records and will not invent quotes."
                ),
                "llm_offline": False,
                "citations": [],
                "all_hits": [],
            })
            return
        llm_res = call_llm_synthesis(req.get("query", ""), hits) if req.get("use_llm", True) else {
            "explanation": None,
            "cited_ids": [h["record_id"] for h in hits],
            "llm_offline": False,
        }
        # Records the explanation points to come first; the rest still follow, so nothing found is hidden.
        cited_set = set(llm_res["cited_ids"])
        cited_records = [h for h in hits if h["record_id"] in cited_set] + [h for h in hits if h["record_id"] not in cited_set]
        self.send_json({
            "query": req.get("query", ""),
            "refused": False,
            "ai_explanation": llm_res["explanation"],
            "llm_offline": llm_res.get("llm_offline", False),
            "citations": cited_records,
            "cited_ids": llm_res["cited_ids"],
            "sources": llm_res.get("sources", []),
            "all_hits": hits,
        })


def main():
    port = int(os.environ.get("TATTVA_PORT", "8000"))
    server = ThreadingHTTPServer(("127.0.0.1", port), TattvaHandler)
    print(f"[INFO] Tattva stdlib server listening on http://127.0.0.1:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
