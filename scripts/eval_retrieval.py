#!/usr/bin/env python3
"""
Phase 4: 30-Query Santmat Retrieval Ablation Harness
----------------------------------------------------
Measures Book-Hit@5, Book-Hit@10, and MRR@10 for the current
FTS5 + Hinglish + Shabdarth glossary baseline (and ready to compare
against hinglish-embed-small, multilingual-e5-small, and BAAI/bge-m3).
"""

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from server.stdlib_server import search_records


def main():
    queries = json.loads((BASE_DIR / "eval" / "santmat_30_queries.json").read_text(encoding="utf-8"))
    stats = defaultdict(lambda: {"n": 0, "hit5": 0, "hit10": 0, "mrr10": 0.0, "ms": 0.0})
    misses = []

    for item in queries:
        t0 = time.perf_counter()
        hits = search_records(item["query"], top_k=10)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        expected = set(item["expect_books"])
        hit_books = [h["book_id"] for h in hits]

        rank = None
        for idx, bid in enumerate(hit_books, start=1):
            if bid in expected:
                rank = idx
                break

        for bucket in ("ALL", item["lang"]):
            s = stats[bucket]
            s["n"] += 1
            s["ms"] += elapsed_ms
            if rank is not None and rank <= 5:
                s["hit5"] += 1
            if rank is not None and rank <= 10:
                s["hit10"] += 1
                s["mrr10"] += 1.0 / rank

        if rank is None or rank > 5:
            misses.append({"id": item["id"], "lang": item["lang"], "query": item["query"], "top3": hit_books[:3]})

    print("=== Tattva FTS5 + Hinglish + Glossary Baseline (30 Queries) ===")
    report = {}
    for bucket in ("ALL", "hi", "hinglish", "en"):
        s = stats[bucket]
        if s["n"] == 0:
            continue
        row = {
            "queries": s["n"],
            "hit@5": round(s["hit5"] / s["n"], 3),
            "hit@10": round(s["hit10"] / s["n"], 3),
            "mrr@10": round(s["mrr10"] / s["n"], 3),
            "avg_ms": round(s["ms"] / s["n"], 1),
        }
        report[bucket] = row
        print(f"  {bucket:8s} | n={row['queries']:2d} | Hit@5={row['hit@5']:.3f} | Hit@10={row['hit@10']:.3f} | MRR@10={row['mrr@10']:.3f} | {row['avg_ms']} ms")

    out_path = BASE_DIR / "eval" / "baseline_fts5_report.json"
    out_path.write_text(json.dumps({"metrics": report, "misses": misses}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nMisses outside Top-5: {len(misses)}")
    for m in misses:
        print(f"  - [{m['lang']}] {m['id']}: {m['query']} -> got {m['top3']}")
    print(f"Saved report to {out_path}")


if __name__ == "__main__":
    main()
