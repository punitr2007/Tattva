#!/usr/bin/env python3
"""
Phase 3: Canonical Structure Parsers (HymnParser & ProseParser)
---------------------------------------------------------------
Reads book_registry.yaml and extracted_pages/<book_id>/page_XXXX.txt,
emitting canonical JSONL records in structured_records/ plus a unified
glossary_lexicon.json for deterministic query expansion.
"""

import json
import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

BASE_DIR = Path("/home/punit/Local_Codebase/Projects/Ideas/Tattva")
REGISTRY_PATH = BASE_DIR / "book_registry.yaml"
PAGES_DIR = BASE_DIR / "extracted_pages"
OUT_DIR = BASE_DIR / "structured_records"

# Hymn & commentary boundary markers
VERSE_START_RE = re.compile(
    r"^(?:।।\s*मूल\s*पद्य\s*।।|पद्य\s*\d*|भजन\s*\d*|दोहा\s*\d*|सोरठा\s*\d*|पद\s*\d*)",
    re.I,
)
COMMENTARY_START_RE = re.compile(
    r"^(?:अर्थ\s*[—:-]|पद्यार्थ\s*[—:-]|भावार्थ\s*[—:-]|टीका\s*[—:-]|व्याख्या\s*[—:-])"
)
GLOSSARY_START_RE = re.compile(r"^(?:शब्दार्थ\s*[—:-]?|शब्दावली\s*[—:-]?)")
HYMN_END_NUM_RE = re.compile(r"।।\s*(\d+|[०-९]+)\s*।।\s*$")
PRINTED_PAGE_HDR_RE = re.compile(r"^\s*(?:\(?\s*([ivxlcdm]+|\d+|[०-९]+)\s*\)?)\b")

DEVA_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def normalize_digits(s: str) -> str:
    return s.translate(DEVA_DIGITS)


def read_book_pages(book_id: str) -> Tuple[Dict, List[Dict]]:
    book_dir = PAGES_DIR / book_id
    manifest = json.loads((book_dir / "manifest.json").read_text(encoding="utf-8"))
    pages = []
    for p in manifest["pages"]:
        raw = (book_dir / p["txt_file"]).read_text(encoding="utf-8")
        body = raw.split("\n\n", 1)[1] if "\n\n" in raw else raw
        lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
        # Detect printed page number from first line if present
        printed = str(p["logical_page"])
        if lines:
            m = PRINTED_PAGE_HDR_RE.match(lines[0])
            if m and len(m.group(1)) <= 5:
                printed = normalize_digits(m.group(1))
        pages.append({
            "logical_page": p["logical_page"],
            "pdf_page": p["pdf_page"],
            "printed_page": printed,
            "lines": lines,
            "text": "\n".join(lines),
        })
    return manifest, pages


def extract_glossary_pairs(text: str) -> Dict[str, str]:
    """Parse 'शब्द—अर्थ; शब्द = अर्थ' style glossary entries."""
    pairs = {}
    for seg in re.split(r"[;।\n]+", text):
        seg = seg.strip()
        if not seg:
            continue
        m = re.match(r"^([^—:=–-]{1,35})\s*[—:=–-]\s*(.{2,120})$", seg)
        if m:
            k = unicodedata.normalize("NFC", m.group(1).strip())
            v = unicodedata.normalize("NFC", m.group(2).strip())
            if k and v:
                pairs[k] = v
    return pairs


def make_record(
    book: Dict,
    file_hash: str,
    rec_num: int,
    record_type: str,
    section: str,
    hymn_number: Optional[str],
    title: str,
    parent_discourse_id: Optional[str],
    chunk_index: Optional[int],
    verse_text: str,
    glossary: Dict[str, str],
    commentary: str,
    printed_pages: List[str],
    pdf_pages: List[int],
) -> Dict:
    bid = book["book_id"]
    suffix = f"hymn_{rec_num:04d}" if record_type == "hymn" else f"sec_{rec_num:04d}"
    return {
        "record_id": f"{bid}__{suffix}",
        "book_id": bid,
        "work_group_id": book["work_group_id"],
        "book_title": book["book_title"],
        "tradition": book["tradition"],
        "author": book["author"],
        "commentator": book["commentator"],
        "translator": book.get("translator"),
        "edition": book["edition"],
        "status": book["status"],
        "language": book["language"],
        "record_type": record_type,
        "section": section,
        "hymn_number": hymn_number,
        "title": title,
        "parent_discourse_id": parent_discourse_id,
        "chunk_index": chunk_index,
        "verse_text": verse_text.strip(),
        "glossary": glossary,
        "commentary": commentary.strip(),
        "printed_pages": list(dict.fromkeys(printed_pages)),
        "pdf_pages": list(dict.fromkeys(pdf_pages)),
        "source_file": book["source_file"],
        "source_file_hash": f"sha256:{file_hash}",
    }


def parse_hymn_book(book: Dict, manifest: Dict, pages: List[Dict]) -> List[Dict]:
    """Parse verse + शब्दार्थ + अर्थ/पद्यार्थ books into hymn-level records."""
    records = []
    file_hash = manifest["source_file_hash"]

    cur_verse: List[str] = []
    cur_gloss: List[str] = []
    cur_comm: List[str] = []
    cur_pp: List[str] = []
    cur_pdfp: List[int] = []
    cur_hymn_num: Optional[str] = None
    mode = "comm"  # 'verse' | 'gloss' | 'comm'
    rec_idx = 0

    def flush():
        nonlocal rec_idx, cur_verse, cur_gloss, cur_comm, cur_pp, cur_pdfp, cur_hymn_num
        v_txt = "\n".join(cur_verse).strip()
        c_txt = "\n".join(cur_comm).strip()
        g_dict = extract_glossary_pairs("\n".join(cur_gloss))
        if len(v_txt) + len(c_txt) >= 40:
            rec_idx += 1
            records.append(
                make_record(
                    book=book,
                    file_hash=file_hash,
                    rec_num=rec_idx,
                    record_type="hymn",
                    section=book["book_title"],
                    hymn_number=cur_hymn_num,
                    title="",
                    parent_discourse_id=None,
                    chunk_index=None,
                    verse_text=v_txt,
                    glossary=g_dict,
                    commentary=c_txt,
                    printed_pages=cur_pp or ["1"],
                    pdf_pages=cur_pdfp or [1],
                )
            )
        cur_verse, cur_gloss, cur_comm, cur_pp, cur_pdfp = [], [], [], [], []
        cur_hymn_num = None

    for pg in pages:
        for i, ln in enumerate(pg["lines"]):
            # Skip running header line (first line with page number)
            if i == 0 and len(ln) < 45 and re.search(r"\d", ln):
                continue

            if VERSE_START_RE.match(ln):
                if cur_verse or cur_comm:
                    flush()
                mode = "verse"
                cur_pp.append(pg["printed_page"])
                cur_pdfp.append(pg["pdf_page"])
                continue
            elif GLOSSARY_START_RE.match(ln):
                mode = "gloss"
                cur_gloss.append(ln)
                cur_pp.append(pg["printed_page"])
                cur_pdfp.append(pg["pdf_page"])
                continue
            elif COMMENTARY_START_RE.match(ln):
                mode = "comm"
                cur_comm.append(ln)
                cur_pp.append(pg["printed_page"])
                cur_pdfp.append(pg["pdf_page"])
                continue

            # Detect numbered verse endings (e.g. ।।1।।) when in commentary mode
            m_end = HYMN_END_NUM_RE.search(ln)
            if mode == "verse":
                cur_verse.append(ln)
                if m_end and not cur_hymn_num:
                    cur_hymn_num = normalize_digits(m_end.group(1))
            elif mode == "gloss":
                cur_gloss.append(ln)
            else:
                cur_comm.append(ln)
                # If a commentary grows very large without explicit verse marker, split cleanly
                if sum(len(x) for x in cur_comm) > 2200 and ln.endswith(("।", "।।")):
                    flush()

            cur_pp.append(pg["printed_page"])
            cur_pdfp.append(pg["pdf_page"])

    flush()
    return records


def parse_prose_book(book: Dict, manifest: Dict, pages: List[Dict], target_words: int = 320) -> List[Dict]:
    """Parse prose/discourse books into ~320-word parent-child chunks."""
    records = []
    file_hash = manifest["source_file_hash"]
    bid = book["book_id"]

    buf_lines: List[str] = []
    buf_pp: List[str] = []
    buf_pdfp: List[int] = []
    word_count = 0
    rec_idx = 0
    discourse_idx = 1
    chunk_idx = 0

    def flush(overlap_line: Optional[str] = None):
        nonlocal rec_idx, chunk_idx, buf_lines, buf_pp, buf_pdfp, word_count
        txt = "\n".join(buf_lines).strip()
        if len(txt) >= 40:
            rec_idx += 1
            chunk_idx += 1
            records.append(
                make_record(
                    book=book,
                    file_hash=file_hash,
                    rec_num=rec_idx,
                    record_type="prose_section",
                    section=book["book_title"],
                    hymn_number=None,
                    title="",
                    parent_discourse_id=f"{bid}__disc_{discourse_idx:03d}",
                    chunk_index=chunk_idx,
                    verse_text="",
                    glossary={},
                    commentary=txt,
                    printed_pages=buf_pp or ["1"],
                    pdf_pages=buf_pdfp or [1],
                )
            )
        buf_lines = [overlap_line] if overlap_line else []
        buf_pp = [buf_pp[-1]] if (overlap_line and buf_pp) else []
        buf_pdfp = [buf_pdfp[-1]] if (overlap_line and buf_pdfp) else []
        word_count = len(overlap_line.split()) if overlap_line else 0

    for pg in pages:
        for i, ln in enumerate(pg["lines"]):
            if i == 0 and len(ln) < 45 and re.search(r"\d", ln):
                continue
            buf_lines.append(ln)
            buf_pp.append(pg["printed_page"])
            buf_pdfp.append(pg["pdf_page"])
            word_count += len(ln.split())

            if word_count >= target_words and ln.endswith(("।", "।।", ".", "?", "!")):
                flush(overlap_line=ln)

    flush()
    return records


def main():
    registry = yaml.safe_load(REGISTRY_PATH.read_text(encoding="utf-8"))["books"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    all_records: List[Dict] = []
    glossary_lexicon: Dict[str, List[str]] = {}

    for book in registry:
        ptype = book["parser_type"]
        if ptype == "skip_ocr":
            print(f"[SKIP-OCR] {book['source_file']}")
            continue

        bid = book["book_id"]
        if not (PAGES_DIR / bid / "manifest.json").exists():
            print(f"[MISSING] {bid}")
            continue

        manifest, pages = read_book_pages(bid)
        if ptype == "hymn":
            recs = parse_hymn_book(book, manifest, pages)
        else:
            recs = parse_prose_book(book, manifest, pages)

        book_out = OUT_DIR / f"{bid}.jsonl"
        with open(book_out, "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                for k, v in r["glossary"].items():
                    glossary_lexicon.setdefault(k, [])
                    if v not in glossary_lexicon[k]:
                        glossary_lexicon[k].append(v)

        all_records.extend(recs)
        print(f"[PARSED] {bid} ({ptype}) -> {len(recs)} records")

    with open(OUT_DIR / "all_records.jsonl", "w", encoding="utf-8") as f:
        for r in all_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    (OUT_DIR / "glossary_lexicon.json").write_text(
        json.dumps(glossary_lexicon, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nTotal structured records: {len(all_records)}")
    print(f"Total glossary terms: {len(glossary_lexicon)}")


if __name__ == "__main__":
    main()
