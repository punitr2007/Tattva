#!/usr/bin/env python3
"""
Tattva Book Extractor & Readable Unicode PDF Builder
---------------------------------------------------
1. Extracts text at the PyMuPDF span level, routing each span by its font name
   to the appropriate legacy-to-Unicode decoder (WalkmanChanakya, KrutiDev,
   Khalnayak/Agra/Amar/Ajay, Shree-Lipi, etc.) while preserving English/Unicode spans.
2. Applies page.rotation_matrix to get true visual coordinates and splits 2-up
   landscape book sheets into Left and Right logical pages.
3. Writes page-wise UTF-8 .txt files + manifest.json per book.
4. Optionally compiles the extracted .txt pages into clean, searchable Unicode
   Devanagari PDFs for human reading and side-by-side verification.
"""

import argparse
import hashlib
import html
import json
import os
import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import krutiextract
import pymupdf

BASE_DIR = Path("/home/punit/Local_Codebase/Projects/Ideas/Tattva")
BOOKS_DIR = BASE_DIR / "MMD_Books"
OUT_TXT_DIR = BASE_DIR / "extracted_pages"
OUT_PDF_DIR = BASE_DIR / "readable_pdfs"
PATCHES_PATH = Path(__file__).parent / "font_patches.json"
FONT_PATCHES = json.loads(PATCHES_PATH.read_text(encoding="utf-8")) if PATCHES_PATH.exists() else {}

# Move chhoti-i matra (\u093f) trapped before virama+consonant (e.g. दि्र -> द्रि)
CHHOTI_I_CLUSTER_RE = re.compile(r"\u093f((?:\u094d[\u0915-\u0939])+)")

NOTO_SERIF_HI = "/usr/share/fonts/noto/NotoSerifDevanagari-Regular.ttf"
NOTO_SANS_HI = "/usr/share/fonts/noto/NotoSansDevanagari-Regular.ttf"

# Symbol / border fonts to strip completely
BORDER_FONT_RE = re.compile(
    r"symbol|wingdings|webdings|commonbullets|monotypesorts|msreferencespecialty",
    re.I,
)
# Repeated border glyphs in Times/Arial (e.g. '888888...', '...')
BORDER_TEXT_RE = re.compile(r"^[\s8\-_=*~•·\uf000-\uf8ff]{5,}$")

# Font family routing
WALKMAN_RE = re.compile(r"walkman|chanakya", re.I)
KRUTI_LIKE_RE = re.compile(
    r"kruti|devlys|khalnayak|amar|ajay|agra|krishna|kundli|shivaji", re.I
)
SHREELIPI_RE = re.compile(r"shree|dv_me|shreelipi", re.I)
AAKRITI_RE = re.compile(r"aakriti", re.I)
APS_RE = re.compile(r"aps-?dv|priyanka", re.I)
SHUSHA_RE = re.compile(r"shusha|susha", re.I)
BENGALI_LEGACY_RE = re.compile(r"stm-bnp|arjun", re.I)


def slugify(rel_path: str) -> str:
    stem = os.path.splitext(rel_path)[0]
    s = re.sub(r"[^a-zA-Z0-9]+", "_", stem).strip("_").lower()
    return s


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def decode_span(text: str, font_name: str) -> Tuple[str, str]:
    """Decode a single text span based on its PDF font name."""
    if not text or not text.strip():
        return text, "empty"

    clean_font = font_name.split("+", 1)[-1]
    if BORDER_FONT_RE.search(clean_font) or BORDER_TEXT_RE.match(text.strip()):
        return "", "stripped_border"

    # Strip private-use area glyphs (e.g. \uf076 decorative bullets)
    if any("\uf000" <= ch <= "\uf8ff" for ch in text):
        cleaned = "".join(ch for ch in text if not ("\uf000" <= ch <= "\uf8ff"))
        if not cleaned.strip():
            return "", "stripped_pua"
        text = cleaned

    # Already contains Unicode Devanagari or Bengali? Pass through.
    if any(("\u0900" <= ch <= "\u097f") or ("\u0980" <= ch <= "\u09ff") for ch in text):
        return unicodedata.normalize("NFC", text), "unicode_passthrough"

    if WALKMAN_RE.search(clean_font):
        profile = "walkman"
        patch = FONT_PATCHES.get(profile, {})
        for k, v in patch.get("pre_replace", {}).items():
            text = text.replace(k, v)
        dec = krutiextract.walkman_to_unicode(text)
    elif KRUTI_LIKE_RE.search(clean_font):
        profile = "krutidev_family"
        patch = FONT_PATCHES.get(profile, {})
        for k, v in patch.get("pre_replace", {}).items():
            text = text.replace(k, v)
        dec = krutiextract.krutidev_to_unicode(text)
    elif SHREELIPI_RE.search(clean_font):
        profile = "shreelipi"
        patch = FONT_PATCHES.get(profile, {})
        for k, v in patch.get("pre_replace", {}).items():
            text = text.replace(k, v)
        dec = krutiextract.shreelipi_to_unicode(text)
    elif AAKRITI_RE.search(clean_font):
        dec = krutiextract.aakriti_to_unicode(text)
        profile = "aakriti"
    elif APS_RE.search(clean_font):
        dec = krutiextract.aps_to_unicode(text)
        profile = "aps"
    elif SHUSHA_RE.search(clean_font):
        dec = krutiextract.shusha_to_unicode(text)
        profile = "shusha"
    elif BENGALI_LEGACY_RE.search(clean_font):
        return text, "legacy_bengali_unmapped"
    else:
        # Standard Latin / English / numbers (Arial, TimesNewRoman, Tahoma, etc.)
        return text, "latin_passthrough"

    # Post-process common legacy artifacts & Devanagari cluster normalization
    for k, v in FONT_PATCHES.get(profile, {}).get("post_replace", {}).items():
        dec = dec.replace(k, v)
    dec = dec.replace("μ", "—")
    dec = CHHOTI_I_CLUSTER_RE.sub(r"\1" + "\u093f", dec)
    dec = unicodedata.normalize("NFC", dec)
    return dec, profile


def transform_bbox(bbox: Tuple[float, float, float, float], mat: pymupdf.Matrix) -> Tuple[float, float, float, float]:
    r = pymupdf.Rect(bbox) * mat
    return (r.x0, r.y0, r.x1, r.y1)


def extract_logical_pages(page: pymupdf.Page) -> List[Dict]:
    """
    Extract spans in true visual coordinates, detect 2-up landscape layout,
    and return 1 or 2 logical page dicts with ordered text lines.
    """
    rect = page.rect
    mat = page.rotation_matrix
    data = page.get_text("dict")

    spans = []
    profiles_used = set()

    for block in data.get("blocks", []):
        if "lines" not in block:
            continue
        for line in block["lines"]:
            for s in line.get("spans", []):
                raw = s.get("text", "")
                if not raw.strip():
                    continue
                dec, prof = decode_span(raw, s.get("font", ""))
                profiles_used.add(prof)
                if not dec.strip():
                    continue
                x0, y0, x1, y1 = transform_bbox(s["bbox"], mat)
                spans.append({
                    "x0": x0,
                    "y0": y0,
                    "x1": x1,
                    "y1": y1,
                    "xc": (x0 + x1) / 2.0,
                    "yc": (y0 + y1) / 2.0,
                    "text": dec,
                })

    if not spans:
        return [{"half": "full", "text": "", "profiles": sorted(profiles_used)}]

    # Detect 2-up landscape layout: width > height * 1.15 and spans on both sides
    mid_x = rect.width / 2.0
    is_landscape = rect.width > rect.height * 1.15
    left_spans = [s for s in spans if s["xc"] < mid_x]
    right_spans = [s for s in spans if s["xc"] >= mid_x]

    if is_landscape and len(left_spans) >= 5 and len(right_spans) >= 5:
        halves = [("left", left_spans), ("right", right_spans)]
    else:
        halves = [("full", spans)]

    logical_pages = []
    for half_name, h_spans in halves:
        # Group spans into visual lines by y-center tolerance (~5 pts)
        h_spans.sort(key=lambda s: (round(s["yc"] / 5.0), s["x0"]))
        lines: List[List[Dict]] = []
        for s in h_spans:
            if not lines or abs(s["yc"] - lines[-1][0]["yc"]) > 6.0:
                lines.append([s])
            else:
                lines[-1].append(s)

        text_lines = []
        for ln in lines:
            ln.sort(key=lambda s: s["x0"])
            # Deduplicate fake-bold / shadow spans at nearly identical positions
            deduped = []
            for s in ln:
                t = s["text"].strip()
                if not t:
                    continue
                if deduped and deduped[-1]["text"].strip() == t and abs(deduped[-1]["x0"] - s["x0"]) < 3.0:
                    continue
                deduped.append(s)
            joined = " ".join(s["text"].strip() for s in deduped)
            # Collapse excessive internal spaces while keeping readability
            joined = re.sub(r" {2,}", " ", joined).strip()
            # Line-level Devanagari cluster & NFC normalization across span boundaries
            joined = CHHOTI_I_CLUSTER_RE.sub(r"\1" + "\u093f", joined)
            joined = unicodedata.normalize("NFC", joined)
            if joined:
                text_lines.append(joined)

        logical_pages.append({
            "half": half_name,
            "text": "\n".join(text_lines),
            "profiles": sorted(profiles_used),
        })

    return logical_pages


def devanagari_quality(text: str) -> Dict:
    deva = sum(1 for c in text if "\u0900" <= c <= "\u097f")
    beng = sum(1 for c in text if "\u0980" <= c <= "\u09ff")
    latin = sum(1 for c in text if ("a" <= c <= "z") or ("A" <= c <= "Z"))
    alpha = deva + beng + latin
    ratio = round(deva / alpha, 3) if alpha > 0 else 0.0
    return {
        "chars": len(text),
        "devanagari_chars": deva,
        "bengali_chars": beng,
        "latin_chars": latin,
        "devanagari_ratio": ratio,
    }


def process_book(pdf_path: Path, rel_path: str, build_pdf: bool = True) -> Dict:
    slug = slugify(rel_path)
    book_out_dir = OUT_TXT_DIR / slug
    book_out_dir.mkdir(parents=True, exist_ok=True)

    doc = pymupdf.open(pdf_path)
    file_hash = sha256_file(pdf_path)

    page_records = []
    logical_idx = 0
    quarantined_pages = 0

    for pdf_page_idx in range(len(doc)):
        page = doc[pdf_page_idx]
        lpages = extract_logical_pages(page)
        for lp in lpages:
            logical_idx += 1
            q = devanagari_quality(lp["text"])
            is_english_book = "philosophy_of_liberation" in slug
            needs_review = (
                q["chars"] < 30
                or (not is_english_book and q["devanagari_ratio"] < 0.45 and q["bengali_chars"] < 30)
                or "legacy_bengali_unmapped" in lp["profiles"]
            )
            if needs_review:
                quarantined_pages += 1

            txt_name = f"page_{logical_idx:04d}.txt"
            txt_path = book_out_dir / txt_name
            header = (
                f"=== SOURCE: {rel_path} | PDF_PAGE: {pdf_page_idx + 1} "
                f"({lp['half']}) | LOGICAL_PAGE: {logical_idx} "
                f"| DEVA_RATIO: {q['devanagari_ratio']} ===\n\n"
            )
            txt_path.write_text(header + lp["text"] + "\n", encoding="utf-8")

            page_records.append({
                "logical_page": logical_idx,
                "pdf_page": pdf_page_idx + 1,
                "half": lp["half"],
                "txt_file": txt_name,
                "profiles": lp["profiles"],
                "quality": q,
                "needs_review": needs_review,
            })

    manifest = {
        "book_slug": slug,
        "source_file": rel_path,
        "source_file_hash": file_hash,
        "pdf_pages": len(doc),
        "logical_pages": logical_idx,
        "quarantined_pages": quarantined_pages,
        "pages": page_records,
    }
    (book_out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    readable_pdf_path = None
    if build_pdf:
        readable_pdf_path = build_readable_pdf(slug, rel_path, book_out_dir, page_records)

    return {
        "book_slug": slug,
        "source_file": rel_path,
        "pdf_pages": len(doc),
        "logical_pages": logical_idx,
        "quarantined_pages": quarantined_pages,
        "readable_pdf": str(readable_pdf_path) if readable_pdf_path else None,
    }


def build_readable_pdf(slug: str, title: str, book_out_dir: Path, page_records: List[Dict]) -> Path:
    """Compile extracted UTF-8 page_*.txt files into a clean, searchable Unicode PDF."""
    OUT_PDF_DIR.mkdir(parents=True, exist_ok=True)
    out_pdf = OUT_PDF_DIR / f"{slug}.pdf"

    parts = [
        f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
@font-face {{
    font-family: "NotoDeva";
    src: url("NotoSerifDevanagari-Regular.ttf");
}}
@page {{
    size: A4;
    margin: 18mm 18mm 18mm 18mm;
}}
body {{
    font-family: "NotoDeva", "Noto Serif Devanagari", serif;
    font-size: 11.5pt;
    line-height: 1.55;
    color: #1a1a1a;
}}
.page-block {{
    page-break-after: always;
}}
.page-block:last-child {{
    page-break-after: auto;
}}
.page-hdr {{
    font-size: 8.5pt;
    color: #666666;
    border-bottom: 0.5pt solid #cccccc;
    padding-bottom: 3pt;
    margin-bottom: 10pt;
}}
pre {{
    font-family: "NotoDeva", "Noto Serif Devanagari", serif;
    white-space: pre-wrap;
    word-wrap: break-word;
    margin: 0;
    font-size: 11.5pt;
    line-height: 1.6;
}}
</style>
</head>
<body>
"""
    ]

    for rec in page_records:
        raw_txt = (book_out_dir / rec["txt_file"]).read_text(encoding="utf-8")
        # Strip our === SOURCE: ... === metadata line for clean reading
        body = raw_txt.split("\n\n", 1)[1] if "\n\n" in raw_txt else raw_txt
        escaped = html.escape(body.strip())
        hdr = html.escape(f"{title}  |  Page {rec['logical_page']} (PDF p.{rec['pdf_page']} {rec['half']})")
        parts.append(
            f'<div class="page-block"><div class="page-hdr">{hdr}</div><pre>{escaped}</pre></div>\n'
        )

    parts.append("</body></html>")
    archive = pymupdf.Archive("/usr/share/fonts/noto")
    story = pymupdf.Story("".join(parts), archive=archive)
    writer = pymupdf.DocumentWriter(str(out_pdf))
    mediabox = pymupdf.paper_rect("a4")
    where = mediabox + (36, 36, -36, -36)
    more = True
    while more:
        dev = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(dev, pymupdf.Identity)
        writer.end_page()
    writer.close()
    return out_pdf


def main():
    parser = argparse.ArgumentParser(description="Extract Tattva MMD_Books page-wise and build Unicode PDFs.")
    parser.add_argument("--books", nargs="*", help="Optional relative PDF paths under MMD_Books to process.")
    parser.add_argument("--no-pdf", action="store_true", help="Skip building readable Unicode PDFs.")
    args = parser.parse_args()

    if args.books:
        targets = [(BOOKS_DIR / b, b) for b in args.books]
    else:
        targets = [
            (p, str(p.relative_to(BOOKS_DIR)))
            for p in sorted(BOOKS_DIR.rglob("*.pdf"))
        ]

    summaries = []
    for pdf_path, rel_path in targets:
        if not pdf_path.exists():
            print(f"[SKIP] Not found: {pdf_path}")
            continue
        res = process_book(pdf_path, rel_path, build_pdf=not args.no_pdf)
        summaries.append(res)
        print(
            f"[OK] {res['source_file']} -> {res['logical_pages']} pages "
            f"(quarantined: {res['quarantined_pages']})"
        )

    OUT_TXT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_TXT_DIR / "batch_summary.json").write_text(
        json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
