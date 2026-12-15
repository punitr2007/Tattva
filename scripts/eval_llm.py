#!/usr/bin/env python3
"""
Compare local chat models on the AI explanation: speed, citations and words that
cannot be traced to the passages the model was given.

  python scripts/eval_llm.py --models qwen/qwen3-4b-2507 google/gemma-4-e4b \
      --url http://127.0.0.1:1234/v1 --per-lang 3

Questions come from eval/doubts.jsonl (answerable ones, dev split). Needs the
model server running; it never starts or stops one.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from server import stdlib_server as srv  # noqa: E402

WORD = re.compile(r"[ऀ-ॿ]{4,}")
QUOTE = re.compile(r"[“\"‘']([^”\"’']{8,})[”\"’']")


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def sample(per_lang: int):
    rows = [json.loads(line) for line in open(ROOT / "eval" / "doubts.jsonl", encoding="utf-8")]
    rows = [r for r in rows if r["answerable"] and r["split"] == "dev"]
    picked = []
    for lang in ("hi", "hinglish", "en"):
        picked += [r for r in rows if r["lang"] == lang][:per_lang]
    return picked


def untraceable(answer: str, used, question: str) -> float:
    """Share of Devanagari words (4+ letters) whose first four letters appear in no given passage."""
    source = norm(" ".join(h.get("passage", "") for h in used) + " " + question)
    stems = {w[:4] for w in WORD.findall(source)}
    words = WORD.findall(re.sub(r"\[\d+\]", "", answer))
    return sum(w[:4] not in stems for w in words) / len(words) if words else 0.0


def invented_quotes(answer: str, used) -> int:
    source = norm(" ".join(h.get("passage", "") for h in used))
    return sum(norm(q) not in source for q in QUOTE.findall(answer))


def run(model: str, questions, verbose: bool):
    srv.LLM_MODEL = model
    # Load the model before timing starts.
    srv.call_llm_synthesis("hi", [{"record_id": "x", "book_title": "t", "printed_pages": ["1"], "passage": "नमस्ते",
                                   "verse_text": "", "commentary": ""}])
    out = []
    for r in questions:
        hits = srv.retrieve(r["query"], top_k=6)
        start = time.time()
        res = srv.call_llm_synthesis(r["query"], hits)
        secs = time.time() - start
        used = hits[: srv.LLM_PASSAGES]
        answer = res.get("explanation") or ""
        row = {
            "id": r["id"], "lang": r["lang"], "seconds": round(secs, 1), "answered": not res.get("llm_offline"),
            "cited": len(res["cited_ids"]) if not res.get("llm_offline") else 0,
            "untraceable": round(untraceable(answer, used, r["query"]), 2),
            "invented_quotes": invented_quotes(answer, used), "words": len(answer.split()), "answer": answer,
        }
        out.append(row)
        if verbose:
            print(f"  {r['id']:16s} {row['seconds']:6.1f}s answered={row['answered']} cited={row['cited']} "
                  f"untraceable={row['untraceable']:.2f} invented={row['invented_quotes']}")
    return out


def summary(rows):
    n = len(rows)
    ok = [r for r in rows if r["answered"]]
    mean = lambda key: round(sum(r[key] for r in ok) / len(ok), 2) if ok else None
    return {
        "questions": n, "answered": len(ok), "with_citation": sum(r["cited"] > 0 for r in ok),
        "seconds_mean": mean("seconds"), "seconds_max": max((r["seconds"] for r in rows), default=None),
        "untraceable_mean": mean("untraceable"), "invented_quotes": sum(r["invented_quotes"] for r in ok),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:1234/v1")
    ap.add_argument("--per-lang", type=int, default=3)
    ap.add_argument("--out", default=str(ROOT / "eval" / "llm_report.json"))
    args = ap.parse_args()
    srv.LLM_BASE_URL = args.url
    questions = sample(args.per_lang)
    report = {"settings": {"passages": srv.LLM_PASSAGES, "chars": srv.LLM_CHARS, "max_tokens": srv.LLM_MAX_TOKENS},
              "models": {}}
    for model in args.models:
        print(model, flush=True)
        rows = run(model, questions, verbose=True)
        report["models"][model] = {"summary": summary(rows), "rows": rows}
        print("  ->", report["models"][model]["summary"], flush=True)
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", args.out)


if __name__ == "__main__":
    main()
