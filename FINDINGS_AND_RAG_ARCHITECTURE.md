# Tattva Corpus Audit & Robust Spiritual RAG Architecture

> **Scope**: Empirical audit of all **49 PDFs (4,973 PDF pages)** in [`MMD_Books/`](file:///home/punit/Local_Codebase/Projects/Ideas/Tattva/MMD_Books) and the technical blueprint for building an extensible, citation-strict, multi-book spiritual RAG system.
>
> **Machine-readable audit**: [`corpus_audit.json`](file:///home/punit/Local_Codebase/Projects/Ideas/Tattva/corpus_audit.json)

---

## 1. Empirical Corpus Findings (`MMD_Books`)

Running `pdfinfo`, `pdffonts`, and `pdftotext` across all **49 PDFs** (4,973 total PDF pages) revealed several critical realities that directly dictate how the extraction and RAG pipeline must be built:

### 1.1 Encoding & Font Breakdown (Across 49 PDFs)

| Font / Encoding Category | PDFs Using It | Examples Observed in `MMD_Books` | Extraction Requirement |
| :--- | :---: | :--- | :--- |
| **Walkman Chanakya** | **46 / 49** | `WalkmanChanakya901Normal`, `WalkmanChanakya901Bold`, `WalkmanChanakyaBoldx901Normal`, `Walkman-Chanakya-901` | Legacy 8-bit → Unicode Devanagari decoder |
| **KrutiDev** | **35 / 49** | `KrutiDev010`, `021`, `100`, `125`, `160`, `170`, `210`, `400`, `500`, `550`, `670`, `680`, `690`, `692`, `700`, `710` (plus `Kruti-Dev690`, `Kruti-Dev710`) | Legacy 8-bit → Unicode Devanagari decoder |
| **Other Legacy Hindi** | **16 / 49** | `Khalnayak`, `Khalnayak-Bold`, `Amar-Bold`, `AjayNormal-Bold`, `Agra`, `Krishna-Bold` | Custom/extended glyph map or `krutiextract` / OCR fallback |
| **Shree-Lipi Devanagari** | **5 / 49** | `DV_ME_Shree0700` (e.g., *Swami Kamlananda Books* `09`, `11`, `12`, `13`, `14`) | Shree-Lipi profile (`krutiextract` / custom map) |
| **Standard / English / Unicode** | **47 / 49** | `ArialMT`, `TimesNewRomanPSMT`, `Tahoma`, `Cambria`, `Courier` (used for page numbers, English titles, or full English text in `Philosophy-Of-Liberation-Moksha-Darshan.pdf`) | Pass-through **must NOT** be run through Hindi decoders |
| **Symbol / Border Fonts** | **43 / 49** | `Symbol`, `Wingdings-Regular`, `CommonBullets`, `MonotypeSorts` (render as `88888...` or `...` decorative dividers) | Strip/filter during layout cleaning |
| **STM Bengali Legacy** | **1 / 49** | `STM-BNP-Arjun`, `STM-BNP-Arjun-Bold` (`Swami Swaroopananda Books/Bang Bhajnawali Bengali.pdf`, 11 pages) | Bengali legacy font decoder or Bengali OCR |
| **Image-Only (Scanned)** | **1 / 49** | `Swami Swaroopananda Books/Yog Ramayan.pdf` (54 pages, `0` embedded characters, `0` fonts) | Mandatory OCR (Tesseract 5 `hin`, or Surya/PaddleOCR; VLM OCR like `Chitrapathak-2` only if high-VRAM GPU is available) |

### 1.2 Critical Discovery: Mixed Fonts Within Single Books
**Most PDFs in this corpus do NOT use a single font.** For example:
- `Santwani Satik.pdf` (116 PDF pages) mixes `Kruti-Dev690`, `Kruti-Dev710`, `Khalnayak-Bold`, `Khalnayak-Normal`, and `Arial-BoldMT`.
- `Maharshi Menhi - Vachnamrit, PART-1.pdf` (60 PDF pages) mixes `KrutiDev710`, `Walkman-Chanakya-Boldx-901,Bold`, `Arial`, and `TimesNewRoman`.
- `Swami Kamlananda Books/09. Maharshi Mehi Santmat Siddhant Satik .pdf` (69 PDF pages) mixes `DV_ME_Shree0700`, `Arial-BoldMT`, `Tahoma`, and `TimesNewRomanPSMT`.

**Implication:** Document-level font detection will corrupt mixed-font pages. Extraction **must** operate at the **PyMuPDF span level** (`page.get_text("dict")` → blocks → lines → spans), routing each span to the exact decoder matching `span["font"]` while leaving `Arial`/`TimesNewRoman`/English spans untouched.

### 1.3 Layout & Structural Patterns Observed
- **2-up Book Pages per PDF Sheet**: Inspected pages in `Santwani Satik.pdf` (PDF p.15 contains printed pages `23` and `24` with running headers `कबीर साहब` / `सन्तवाणी सटीक`) and `Moksha Darshan.pdf` (PDF p.3 contains printed preface pages `v` and `vi`). Note that `pdftotext` interleaves or stacks columns, and decorative borders appear as long runs of `88888...` or `...`.
- **Two Major Content Archetypes**:
  1. **Verse + Commentary Books** (e.g., *Santwani Satik*, *Bhajnawali*, *Vinay Patrika Sar Satik*, *Santmat Siddhant Satik*): Contain hymn/pad numbers, verse lines, `शब्दार्थ` (glossary), and `अर्थ` / `पद्यार्थ` (commentary).
  2. **Prose / Discourse / Granth Books** (e.g., *Moksha Darshan*, *Satsang Yoga*, *Pravachan Piyush Part-I* [900 pages] & *Part-II* [546 pages], *Maharshi Mehi Abhinandan Granth* [474 pages]): Organized by chapters, numbered topics/sutras, or Q&A discourses rather than hymns.
- **Duplicate / Variant Editions**: Notice both `Satsang sudha Bhag 3.pdf` (60 pages) and `Satsang Sudha Bhag-3.pdf` (69 pages), and Hindi `Moksha Darshan.pdf` (40 pages) alongside English `Philosophy-Of-Liberation-Moksha-Darshan.pdf` (26 pages).

### 1.4 Current Local Environment Readiness
Checked on this machine:
- Available: `python3` (3.14.10), `pdftotext`, `pdffonts`, `pdfinfo`, `pdftoppm`, `tesseract` (currently only `afr` and `osd` traineddata installed).
- Missing (needed for the pipeline): `pymupdf` (`fitz`), `krutiextract`, `hinlegacy`, `tesseract-ocr-hin`, `tesseract-ocr-ben`, and vector/embedding stack (`qdrant-client`, `sentence-transformers` / `FlagEmbedding`).

---

## 2. Complexities to Solve Before Building the RAG

1. **Legacy 8-bit Glyph Encoding vs. Visual Order**:
   - Standard extractors (`pdftotext`, naive `pypdf`) return Latin gibberish (`Hkwfedk` instead of `भूमिका`) and can reorder matras visually (`vkjS` → `आरै` instead of `और`).
   - **Rule**: Always decode the **logical character stream** per font span first; use OCR only for image-only PDFs (`Yog Ramayan.pdf`) or pages that fail the Unicode quality gate.
2. **Conflicting Font Maps (`KrutiDev` vs `WalkmanChanakya` vs `Khalnayak` vs `ShreeLipi`)**:
   - Applying KrutiDev rules to Walkman Chanakya or Shree-Lipi corrupts characters (`कुल` → `वुफल`).
   - Maintain a **font-to-profile router** keyed by normalized `span["font"]` name, and explicitly log any unmapped font names.
3. **2-Up Sheet Splitting & Printed Page Anchoring**:
   - Use PyMuPDF bounding boxes (`x0, y0, x1, y1`) to detect 2-up sheets (left half vs. right half based on `page.rect.width / 2`) or two-column layouts, split them into **logical printed pages** in reading order, strip running headers/footers and decorative border spans, and record **both** `pdf_page` and `printed_page`.
4. **Granularity Mismatch (Chunking vs. Semantic Units)**:
   - Fixed 500-character chunking splits a verse from its `शब्दार्थ` and `अर्थ`, destroying meaning and citations.
   - **Rule**: Verse books must be chunked **one hymn/verse unit per record**; prose/discourse books must be chunked by **section/topic/paragraph boundary** with overlap only within the same discourse.
5. **Orthographic, Dialect & Cross-Lingual Gaps**:
   - Corpus contains archaic/regional spellings (`पुर्ष` vs `पुरुष`, `सतसंग` vs `सत्संग`), Hindi, Sanskrit quotes, Bengali (`Bang Bhajnawali Bengali.pdf`), and English (*Philosophy of Liberation*), while users may query in English, Hinglish, or modern Hindi.
   - **Rule**: Keep the **original text verbatim** (never auto-translate the corpus), bridge languages via multilingual embeddings (`BAAI/bge-m3`), and bridge spelling variants via **corpus-derived glossary expansion**.
6. **Citation Integrity & Commentator Separation**:
   - Never let an LLM paraphrase or reconstruct scripture from memory.
   - Keep `author` and `commentator` strictly separated in metadata so views from different saints/commentators (e.g., Maharshi Mehi vs. Maharshi Santsevi vs. Swami Kamlananda) are attributed separately and never blended into one synthetic quote.

---

## 3. Target Architecture (Extensible for Future Books)

```
PDFs (MMD_Books + future docs)
   │
   ▼
[1. Span-Level Extractor & Layout Splitter]  (PyMuPDF + font router + 2-up splitter + OCR fallback)
   │  ├── Outputs: page-wise clean UTF-8 .txt files (1 file per printed/PDF page for human audit)
   │  └── Quality Gate: Devanagari/Bengali/English ratio check -> Quarantine if < threshold
   ▼
[2. Per-Book Structure Parser]               (Registry of parsers: HymnParser, ProseParser, QAParser)
   │  └── Outputs: Canonical JSONL/YAML records (1 record = 1 hymn or 1 discourse section)
   ▼
[3. Hybrid Indexer]                          (Qdrant: BGE-M3 dense + sparse/BM25 + metadata filters)
   │  └── Plus: Glossary Lexicon extracted from शब्दार्थ for deterministic query expansion
   ▼
[4. Retrieval & Rerank]                      (Query -> Lexicon expansion -> Qdrant hybrid -> bge-reranker-v2-m3)
   │
   ▼
[5. ID-Grounded Answer Synthesizer]          (LLM selects record IDs + writes explanation ONLY;
                                              code injects verbatim [Verse] & [Book commentary] + page citation)
```

### 3.1 Page-Wise Text Output Layout (For Immediate Extraction & Verification)
To satisfy page-wise text extraction cleanly across all 49+ books:
```
Tattva/
├── extracted_pages/
│   └── <book_slug>/
│       ├── manifest.json          # source_file_hash, pdf_pages, printed_pages, font_profile_report, quality_scores
│       ├── page_0001.txt          # UTF-8 decoded text, header metadata (pdf_page, printed_page, confidence)
│       ├── page_0002.txt
│       └── ...
├── structured_records/
│   └── <book_slug>.jsonl          # Canonical schema records
└── quarantine/                    # Pages/books failing Unicode ratio gate for OCR or map tuning
```

### 3.2 Canonical Record Schema (Stable Across All Future Books)
Every parser—regardless of book layout—must emit this exact schema:

```json
{
  "record_id": "santwani_satik__hymn_0074",
  "book_id": "santwani_satik",
  "work_group_id": "santwani_satik",
  "book_title": "सन्तवाणी सटीक",
  "tradition": "Santmat",
  "author": "सन्त कबीर साहब",
  "commentator": "महर्षि मेहीं परमहंस जी महाराज",
  "translator": null,
  "edition": "MMD",
  "status": "primary",
  "language": "hi",
  "record_type": "hymn",
  "section": "सन्त कबीर साहब",
  "hymn_number": "74",
  "title": "",
  "parent_discourse_id": null,
  "chunk_index": null,
  "verse_text": "...",
  "glossary": {"शब्द": "अर्थ"},
  "commentary": "...",
  "printed_pages": ["23", "24"],
  "pdf_pages": [15, 15],
  "source_file": "Santwani Satik.pdf",
  "source_file_hash": "sha256:..."
}
```

### 3.3 Why This Scales to Any Future Document
1. **One Schema, Many Parsers**: Adding a 50th or 500th book only requires adding a `book_registry.yaml` entry (declaring `book_id`, `author`, `commentator`, `language`, `layout_type`, `parser_class`). Retrieval, reranking, and answer generation **never change**.
2. **Idempotent Incremental Ingestion**: `source_file_hash` (SHA-256) ensures re-running the pipeline skips unchanged PDFs and cleanly replaces records if an edition is updated.
3. **Automated Quality Gate**: Every extracted page is scored:
   - `devanagari_ratio = devanagari_chars / total_alpha_chars` (for Hindi books)
   - `residual_latin_gibberish` check (flags unmapped glyphs like `egf"kZ` or `vFkZμ`)
   - Pages failing the threshold are routed to `quarantine/` for OCR (`tesseract -l hin` / `ben`, or Surya/PaddleOCR) or font-map extension—**never silently indexed**.
4. **Zero-Hallucination Quoting**:
   - The LLM receives retrieved records with their `record_id`s and is instructed to cite IDs and explain/synthesize.
   - Application code looks up `record_id` in the canonical store and renders:
     - `[Verse]` (verbatim `verse_text`)
     - `[Book Commentary — <commentator>, <book_title>, p. <printed_page>]` (verbatim `commentary`)
     - `[AI Explanation]` (LLM synthesis referencing the cited passages)

---

## 4. Recommended Toolchain

| Layer | Tool / Model | Role |
| :--- | :--- | :--- |
| **PDF Layout & Span Extraction** | `PyMuPDF` (`fitz`) | Extract spans with exact font names & bounding boxes `(x0, y0, x1, y1)` for 2-up splitting |
| **Legacy Hindi Decoding** | `krutiextract` + `hinlegacy` (+ custom table for `Khalnayak`/`DV_ME_Shree0700`) | Deterministic logical-order decoding per span font |
| **OCR Fallback** | `Tesseract 5` (`hin`, `ben`) → `Surya` / `PaddleOCR` | Lightweight local OCR for `Yog Ramayan.pdf` & quarantined pages (fits local 14 GiB RAM / 4 GB RTX 3050 VRAM; `Chitrapathak-2` reserved for high-VRAM setups) |
| **Embeddings** | `BAAI/bge-m3` | 1024-dim dense + sparse vectors in one multilingual space (Hindi/Bengali/English/Hinglish) |
| **Reranker** | `BAAI/bge-reranker-v2-m3` | Cross-encoder reranking on top-K hybrid candidates |
| **Vector + Keyword DB** | `Qdrant` | Hybrid dense + BM25/sparse search + strict metadata filtering (`book_id`, `commentator`, `language`) |

---

## 5. Step-by-Step Build Order

1. **Environment Setup**:
   - Create a Python virtual environment in `Tattva/.venv` and install `pymupdf`, `krutiextract`, `hinlegacy`.
   - Install Tesseract language packs (`tesseract-ocr-hin`, `tesseract-ocr-ben`) for `Yog Ramayan.pdf` and `Bang Bhajnawali Bengali.pdf`.
2. **Phase 1 — Page-Wise Extractor + 10-Hymn Pilot**:
   - Build `extract_pages.py` using PyMuPDF span-level font routing + 2-up page splitting.
   - Run it first on `Santwani Satik.pdf` and `Moksha Darshan.pdf`; visually verify 10 decoded pages against the PDFs and patch any unmapped `Khalnayak` / `WalkmanChanakya` glyphs.
3. **Phase 2 — Batch Page Extraction Across All 49 Books**:
   - Run `extract_pages.py` on all 49 PDFs → populate `extracted_pages/<book_slug>/page_XXXX.txt` and `quarantine/`.
   - Review `quarantine/` (starting with `Yog Ramayan.pdf` and `Bang Bhajnawali Bengali.pdf`).
4. **Phase 3 — Canonical Structuring**:
   - Implement `HymnParser` (for *Santwani Satik*, *Bhajnawali*s) and `ProseParser` (for *Moksha Darshan*, *Pravachan Piyush*).
   - Validate 100% schema compliance and extract the `शब्दार्थ` glossary lexicon.
5. **Phase 4 — Retrieval Evaluation (Before Adding LLM Generation)**:
   - Index structured records into Qdrant with `BAAI/bge-m3` + BM25.
   - Build a 50-question evaluation set (Hindi, Hinglish, and English queries mapped to expected `record_id`s) and measure Recall@5 / MRR with `bge-reranker-v2-m3`.
6. **Phase 5 — ID-Grounded RAG & UI**:
   - Add the LLM synthesis layer that outputs `record_id` citations, with code-injected verbatim `[Verse]` and `[Book Commentary]` blocks.

---

## 6. Engineering Critique & Verified Edge Cases (Post-Extraction Audit)

After running the initial batch extraction ([`extract_books.py`](file:///home/punit/Local_Codebase/Projects/Ideas/Tattva/scripts/extract_books.py)) across all **49 PDFs (4,973 PDF pages → 7,250 logical pages)**, we empirically verified five subtle edge cases and schema refinements against the actual extracted corpus:

### 6.1 Five Verified Edge Cases

| Edge Case | Empirical Observation in `MMD_Books` | Required Fix Before Indexing |
| :--- | :--- | :--- |
| **A. Line Reassembly & Matra Reordering** | **Confirmed**: `Kamlananda 09` p.5 has **4 multi-font lines** on one page. Additionally, `Vachnamrit PART-1` p.5 (`इन्दि्रय-ज्ञान`) and `Santwani Satik` p.29 (`इन्दि्रयकृत`) show `ि` reordering before `्र` (`द्रि` → `दि्र`), and `Moksha Darshan` p.5 shows `चैथे` for `चौथे`. | Group spans by `line["bbox"]` (`y0` tolerance ~2–3 pt), sort left-to-right by `x0`, decode spans, and run **line-level Devanagari matra/conjunct normalization + `font_patches.json` overrides** rather than isolated span concatenation. |
| **B. 1-Up Two-Column Prose vs. 2-Up Spreads** | **Confirmed**: `Pravachan Piyush Part-I` (900 pages), `Maharshi Mehi Abhinandan Granth` (474 pages), and `Maharshi Harinandan Avinandan Granth` (644 pages) are 1-up (`halves={'full'}`), whereas `Vachnamrit PART-1` (60→120) and `Kamlananda 09` (69→138) are 2-up spreads. | Add an explicit `layout_mode` (`single_col`, `two_col_single_page`, `two_up_spread`) in `book_registry.yaml` backed by aspect ratio + center-gutter whitespace + margin page-number checks. |
| **C. Hymns Spanning Page Boundaries** | **Confirmed**: In `Santwani Satik` (e.g., logical pp. 28–29), verses and `अर्थ` commentaries frequently start on one printed page and finish on the next. | Change `printed_page` / `pdf_page` in the canonical schema from scalars to lists: `"printed_pages": ["23", "24"]`, `"pdf_pages": [15, 15]`. |
| **D. Long Discourses (*Pravachan Piyush*, *Granth*s)** | **Confirmed**: *Pravachan Piyush Part-I* (900 pp.), *Part-II* (546 pp.), and the two *Abhinandan Granth*s (474 & 644 pp.) contain multi-page prose chapters/discourses. | Use a **two-tier parent-child structure** in `ProseParser`: index ~250–450 word sub-topic chunks (respecting headers & Q&A turns) in Qdrant, linked via `parent_discourse_id` for full-context expansion. |
| **E. `BGE-M3` Sparse + Qdrant BM25 for Devanagari** | **Confirmed**: Corpus uses variant spellings (`मेँहीँ` vs `मेहीं`, `पुर्ष` vs `पुरुष`, `।`/`॥` dandas). Default whitespace BM25 mishandles viramas/nuktas/dandas. | Fuse **three** retrieval signals in Qdrant via RRF (`dense` + `bge_sparse` + custom Devanagari-normalized `bm25` stripping `।`/`॥` with NFC/nukta normalization) before `bge-reranker-v2-m3`. |

### 6.2 Schema & Registry Refinements
1. **Cross-Edition Linking (`work_group_id`, `translator`, `tradition`)**:
   - Link Hindi `Moksha Darshan.pdf` and English `Philosophy-Of-Liberation-Moksha-Darshan.pdf` via `work_group_id: "moksha_darshan"` so English queries can surface both the translation and the original Hindi sutra.
2. **Variant Edition Deduplication (`status: "primary" | "variant_edition"`)**:
   - Mark duplicate/variant editions (e.g., `Satsang sudha Bhag 3.pdf` [60 pp.] vs `Satsang Sudha Bhag-3.pdf` [69 pp.]) in `book_registry.yaml` so default retrieval queries only `primary` editions without returning duplicate hits.
3. **Minimal `font_patches.json` Instead of Full Custom Tables**:
   - Since `Khalnayak` and `Amar` share ~90%+ of KrutiDev's map (with ~8–12 conjunct/punctuation differences), diff unmapped/misdecoded glyphs against `pdftoppm` PNGs and maintain a lightweight `font_patches.json` override per font family.

