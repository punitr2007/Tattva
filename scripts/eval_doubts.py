#!/usr/bin/env python3
"""
Passage-level retrieval evaluation on eval/doubts.jsonl
-------------------------------------------------------
Each answerable doubt lists verbatim sentences that answer it. A retrieved record
is correct when its text contains one of them, so the gold answers stay valid after
the corpus is re-chunked.

  hit@5, hit@10, mrr@10   where the answering passage ranks
  llm_sees@5              the sentence is inside the text the LLM is actually given
  refused_unanswerable    off-topic questions that return nothing (higher is better)
  refused_answerable      real questions that return nothing (lower is better)

Tune on the dev split. Use the test split only to confirm a finished change.

Usage: python3 scripts/eval_doubts.py [--split dev|test|all] [--misses]
"""

import argparse
import json
import sys
import unicodedata
from pathlib import Path
from typing import Callable, Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parent.parent
DOUBTS_PATH = BASE_DIR / "eval" / "doubts.jsonl"
# What the server sent the LLM before passage selection; used for hits without "passage".
SNIPPET_CHARS = 900


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def record_text(hit: Dict) -> str:
    return (hit["verse_text"] + "\n" + hit["commentary"]).strip()


def first_rank(hits: List[Dict], evidence: List[str], text_of: Callable = record_text) -> Optional[int]:
    wanted = [normalize(e) for e in evidence]
    for rank, h in enumerate(hits, start=1):
        text = normalize(text_of(h))
        if any(e in text for e in wanted):
            return rank
    return None


def score(rows: List[Dict], search: Callable[[str], List[Dict]], snippet_chars: int = SNIPPET_CHARS) -> Dict:
    n = hit5 = hit10 = sees = refused_ok = refused_bad = unanswerable = 0
    mrr = 0.0
    for row in rows:
        hits = search(row["query"])[:10]
        if not row["answerable"]:
            unanswerable += 1
            refused_ok += not hits
            continue
        n += 1
        refused_bad += not hits
        rank = first_rank(hits, row["evidence"])
        if rank:
            hit5 += rank <= 5
            hit10 += 1
            mrr += 1.0 / rank
        seen = lambda h: h.get("passage") or record_text(h)[:snippet_chars]
        sees += first_rank(hits[:5], row["evidence"], seen) is not None

    def ratio(count, total):
        return round(count / total, 3) if total else None

    return {
        "n": n,
        "hit@5": ratio(hit5, n),
        "hit@10": ratio(hit10, n),
        "mrr@10": ratio(mrr, n),
        "llm_sees@5": ratio(sees, n),
        "n_unanswerable": unanswerable,
        "refused_unanswerable": ratio(refused_ok, unanswerable),
        "refused_answerable": ratio(refused_bad, n),
    }


def stale_ids(rows: List[Dict], texts: List[str]) -> List[str]:
    """Ids of doubts whose evidence no longer appears anywhere in the corpus."""
    corpus = "\x00".join(normalize(t) for t in texts)
    return [r["id"] for r in rows if r["evidence"] and not any(normalize(e) in corpus for e in r["evidence"])]


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    parser.add_argument("--misses", action="store_true", help="list doubts missed in the top 5")
    args = parser.parse_args()

    sys.path.insert(0, str(BASE_DIR))
    from server import stdlib_server as srv

    rows = [json.loads(line) for line in DOUBTS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    conn = srv.get_conn()
    texts = [record_text(r) for r in conn.execute("SELECT verse_text, commentary FROM records")]
    conn.close()
    stale = stale_ids(rows, texts)
    if stale:
        sys.exit(f"Evidence not found in the corpus for: {', '.join(stale)}")
    if args.split != "all":
        rows = [r for r in rows if r["split"] == args.split]

    def fts(query):
        return srv.search_records(query, top_k=10)

    def hybrid(query):
        return srv.retrieve(query, top_k=10)

    modes = {"fts": fts}
    if srv.encode_query_onnx("test") is not None:
        modes["hybrid"] = hybrid
    else:
        print("[INFO] ONNX embedder unavailable; skipping hybrid.")

    report = {}
    for name, search in modes.items():
        report[name] = {"all": score(rows, search)}
        for lang in ("hi", "hinglish", "en"):
            report[name][lang] = score([r for r in rows if r["lang"] == lang], search)
        print(f"\n=== {name} ({args.split} split) ===")
        for bucket, s in report[name].items():
            print(
                f"  {bucket:8s} n={s['n']:3d} hit@5={s['hit@5']:.3f} hit@10={s['hit@10']:.3f} "
                f"mrr@10={s['mrr@10']:.3f} llm_sees@5={s['llm_sees@5']:.3f} "
                f"refused_off_topic={s['refused_unanswerable']:.2f}"
            )
        if args.misses:
            for r in rows:
                if r["answerable"] and not (first_rank(search(r["query"])[:5], r["evidence"])):
                    print(f"  MISS {r['id']}: {r['query']}")

    out = BASE_DIR / "eval" / f"doubts_report_{args.split}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved {out.relative_to(BASE_DIR)}")


if __name__ == "__main__":
    main()
