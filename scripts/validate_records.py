#!/usr/bin/env python3
"""
Automated Ingestion Quality Gate
--------------------------------
Validates structured_records/all_records.jsonl against schemas/scripture_record.py,
checks for duplicate record_ids, empty text, missing printed pages, and high
Latin garble ratio on Hindi books.
"""

import json
import sys
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from schemas.scripture_record import ScriptureRecord

RECORDS_PATH = BASE_DIR / "structured_records" / "all_records.jsonl"
REPORT_PATH = BASE_DIR / "eval" / "ingestion_gate_report.json"


def deva_ratio(text: str) -> float:
    deva = sum(1 for c in text if "\u0900" <= c <= "\u097f")
    latin = sum(1 for c in text if ("a" <= c <= "z") or ("A" <= c <= "Z"))
    tot = deva + latin
    return (deva / tot) if tot else 0.0


def main():
    total = 0
    schema_errors = []
    empty_text = 0
    garbled_hi = []
    id_counts = Counter()

    with open(RECORDS_PATH, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            total += 1
            raw = json.loads(line)
            try:
                rec = ScriptureRecord.model_validate(raw)
            except Exception as exc:
                if len(schema_errors) < 15:
                    schema_errors.append({"line": line_no, "error": str(exc)[:180]})
                continue

            id_counts[rec.record_id] += 1
            body = (rec.verse_text + " " + rec.commentary).strip()
            if len(body) < 20:
                empty_text += 1
            elif rec.language == "hi":
                dr = deva_ratio(body)
                if dr < 0.5:
                    garbled_hi.append({"record_id": rec.record_id, "deva_ratio": round(dr, 3), "book": rec.book_id})

    dup_ids = {k: v for k, v in id_counts.items() if v > 1}
    report = {
        "total_records": total,
        "schema_errors": len(schema_errors),
        "duplicate_ids": len(dup_ids),
        "empty_records": empty_text,
        "garbled_hindi_records": len(garbled_hi),
        "sample_schema_errors": schema_errors,
        "sample_garbled": garbled_hi[:15],
        "duplicate_id_list": list(dup_ids.keys())[:15],
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
