#!/usr/bin/env python3
"""
Tattva Lightweight Home-Server API (Mi A2 / Termux / Homedroid Ready)
--------------------------------------------------------------------
Run with: uvicorn server.app:app --host 0.0.0.0 --port 8000 --workers 1
"""

import json
import os
import re
import sqlite3
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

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

app = FastAPI(title="Tattva Spiritual Library RAG", version="1.1.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

TOKEN_RE = re.compile(r"[\u0900-\u097fA-Za-z0-9]+")

# Lightweight Hinglish -> Devanagari term bridge for offline FTS5 recall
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
    "drishti_yog": ["दृष्टियोग"],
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


class QueryRequest(BaseModel):
    query: str
    top_k: int = 5
    use_llm: bool = True
    book_id: Optional[str] = None
    commentator: Optional[str] = None
    include_variants: bool = False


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

    for tok in tokens:
        mapped = HINGLISH_MAP.get(tok.lower())
        if mapped:
            for m_tok in mapped:
                add_tok(m_tok)
        else:
            add_tok(tok)

    # Expand from book-derived Shabdarth glossary
    for tok in list(expanded)[:6]:
        row = conn.execute("SELECT meanings_json FROM glossary WHERE term = ?", (tok,)).fetchone()
        if row:
            meanings = json.loads(row["meanings_json"])
            for m in meanings[:2]:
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


def call_llm_synthesis(query: str, hits: List[Dict]) -> Dict:
    if not hits:
        return {"explanation": "No matching passages found in the library.", "cited_ids": []}

    context_blocks = []
    for h in hits:
        pages_str = ", ".join(h["printed_pages"][:4])
        snippet = (h["verse_text"] + "\n" + h["commentary"]).strip()[:900]
        context_blocks.append(
            f"[{h['record_id']}] ({h['book_title']} | {h['commentator']} | pp. {pages_str}):\n{snippet}"
        )

    system_prompt = (
        "You are Tattva, a grounded spiritual scripture assistant. "
        "Answer ONLY using the provided passage records. NEVER invent or alter quotes. "
        "Match the user's language (Hindi or English) and return strict JSON: "
        "{\"cited_ids\": [\"...\"], \"explanation\": \"...\"}."
    )
    user_prompt = f"Question: {query}\n\nPassages:\n" + "\n\n".join(context_blocks)

    payload = json.dumps({
        "model": LLM_MODEL,
        "temperature": 0.1,
        "max_tokens": 450,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }).encode("utf-8")

    req = urllib.request.Request(
        f"{LLM_BASE_URL.rstrip('/')}/chat/completions",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {LLM_API_KEY}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            content = data["choices"][0]["message"]["content"].strip()
            m = re.search(r"\{.*\}", content, re.S)
            if m:
                parsed = json.loads(m.group(0))
                return {
                    "explanation": parsed.get("explanation", content),
                    "cited_ids": parsed.get("cited_ids", [h["record_id"] for h in hits[:2]]),
                }
            return {"explanation": content, "cited_ids": [h["record_id"] for h in hits[:2]]}
    except Exception as exc:
        return {
            "explanation": f"Local AI endpoint ({LLM_BASE_URL}) is currently offline ({exc}). Showing verbatim retrieved passages below.",
            "cited_ids": [h["record_id"] for h in hits],
            "llm_offline": True,
        }


@app.get("/")
def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/health")
def health():
    conn = get_conn()
    try:
        total = conn.execute("SELECT COUNT(*) FROM records").fetchone()[0]
        gloss = conn.execute("SELECT COUNT(*) FROM glossary").fetchone()[0]
    finally:
        conn.close()
    tunnel_url = TUNNEL_URL_FILE.read_text(encoding="utf-8").strip() if TUNNEL_URL_FILE.exists() else None
    return {
        "status": "ok",
        "total_records": total,
        "glossary_terms": gloss,
        "llm_url": LLM_BASE_URL,
        "tunnel_url": tunnel_url,
    }


@app.get("/api/filters")
def get_filters():
    conn = get_conn()
    try:
        books = [
            dict(r)
            for r in conn.execute(
                "SELECT DISTINCT book_id, book_title FROM records WHERE status='primary' ORDER BY book_title"
            ).fetchall()
        ]
        commentators = [
            r[0]
            for r in conn.execute(
                "SELECT DISTINCT commentator FROM records WHERE commentator IS NOT NULL ORDER BY commentator"
            ).fetchall()
        ]
        total = conn.execute("SELECT COUNT(*) FROM records").fetchone()[0]
        return {"total_records": total, "books": books, "commentators": commentators}
    finally:
        conn.close()


@app.get("/api/context/{record_id}")
def get_context(record_id: str, window: int = 1):
    conn = get_conn()
    try:
        cur_row = conn.execute(
            "SELECT rowid, * FROM records WHERE record_id = ?", (record_id,)
        ).fetchone()
        if not cur_row:
            raise HTTPException(status_code=404, detail="Record not found")
        rid_num = cur_row["rowid"]
        book_id = cur_row["book_id"]
        rows = conn.execute(
            """
            SELECT rowid, * FROM records
            WHERE book_id = ? AND rowid BETWEEN ? AND ?
            ORDER BY rowid
            """,
            (book_id, rid_num - window, rid_num + window),
        ).fetchall()
        return {
            "target_id": record_id,
            "neighbors": [row_to_dict(r) for r in rows],
        }
    finally:
        conn.close()


@app.get("/api/glossary")
def lookup_glossary(q: str):
    conn = get_conn()
    try:
        rows = conn.execute(
            "SELECT term, meanings_json FROM glossary WHERE term LIKE ? LIMIT 20",
            (f"%{q.strip()}%",),
        ).fetchall()
        return [
            {"term": r["term"], "meanings": json.loads(r["meanings_json"])}
            for r in rows
        ]
    finally:
        conn.close()


@app.post("/api/query")
def query_library(req: QueryRequest):
    hits = search_records(
        query=req.query,
        top_k=req.top_k,
        book_id=req.book_id or None,
        commentator=req.commentator or None,
        include_variants=req.include_variants,
    )
    if not hits:
        return {
            "query": req.query,
            "refused": True,
            "ai_explanation": (
                "No matching passages were found in the indexed Santmat scriptures for this question. "
                "Tattva only answers from verified library records and will not invent quotes."
            ),
            "llm_offline": False,
            "citations": [],
            "all_hits": [],
        }
    llm_res = call_llm_synthesis(req.query, hits) if req.use_llm else {
        "explanation": None,
        "cited_ids": [h["record_id"] for h in hits],
        "llm_offline": False,
    }
    cited_set = set(llm_res["cited_ids"])
    cited_records = [h for h in hits if h["record_id"] in cited_set] or hits
    return {
        "query": req.query,
        "refused": False,
        "ai_explanation": llm_res["explanation"],
        "llm_offline": llm_res.get("llm_offline", False),
        "citations": cited_records,
        "all_hits": hits,
    }
