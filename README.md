<div align="center">

# त Tattva

### Grounded, Citation-Strict RAG & Legacy-Font Extraction Pipeline for Santmat Spiritual Scriptures

*Convert 8-bit legacy Hindi PDFs at the encoding layer first, structure per hymn second, and never let the LLM invent a quote.*

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![SQLite FTS5](https://img.shields.io/badge/Search-SQLite%20FTS5%20%2B%20RRF-003B57?logo=sqlite&logoColor=white)](https://www.sqlite.org/fts5.html)
[![Zero-C-Ext Edge](https://img.shields.io/badge/Edge%20Ready-Mi%20A2%20%2F%20Termux-2EA043?logo=android&logoColor=white)](MI_A2_QUICKSTART.md)
[![Records](https://img.shields.io/badge/Indexed%20Records-6%2C763-F59E0B)](#corpus-extraction-summary)
[![Schema Valid](https://img.shields.io/badge/Schema%20Errors-0-10B981)](#evaluation--quality-gates)

</div>

---

## Why Tattva Exists

Most RAG templates assume clean UTF-8 English PDFs and chop text every 500 characters. On spiritual regional-language books, that breaks before retrieval even starts:

- **Legacy 8-bit glyph encodings**: Born-digital Hindi PDFs use `WalkmanChanakya`, `KrutiDev`, `Khalnayak`, `Amar`, `Ajay`, `Agra`, and `Shree-Lipi` (`DV_ME_Shree0700`)—often **mixed on the same page**.
- **2-up landscape layouts**: Single PDF sheets frequently hold two printed book pages side-by-side (`left` / `right`), rotated `270°`, with decorative border fonts.
- **Scripture vs. commentary boundaries**: Naive fixed-size chunking severs verses from their `शब्दार्थ` (word glossary) and `पद्यार्थ` / `अर्थ` (commentary).
- **Zero-hallucination quoting**: The LLM selects `record_id`s and explains; **application code injects verbatim `[Verse]` and `[Book Commentary]`** anchored to printed page numbers.

---

## Architecture Overview

```mermaid
flowchart LR
    A["49 Legacy PDFs\n(4,973 PDF pages)"] --> B["Span-Level Extractor\n(PyMuPDF + krutiextract\n+ font_patches.json)"]
    B --> C["7,250 Logical Pages\n(UTF-8 .txt + 48 Readable PDFs)"]
    C --> D["Canonical Parsers\n(HymnParser & ProseParser)"]
    D --> E["Pydantic Gate\n(6,851 Records · 0 Schema Errors)"]
    E --> F["Portable tattva.db\n(SQLite FTS5 + Glossary + Vector BLOBs)"]
    F --> G["FastAPI / Zero-Dep Stdlib Server\n(Dark & Parchment Chat UI)"]
    G --> H["Mi A2 Home Server\n(Termux + Cloudflared + Telegram Bot)"]
```

---

## Corpus Extraction Summary

Empirically audited across **49 PDFs (`4,973` PDF pages → `7,250` logical book pages)**:

| Metric | Value |
| :--- | :---: |
| **Source PDFs audited** | `49` (`4,973` PDF pages) |
| **Logical pages extracted** | `7,250` (with 2-up rotation-aware splitting) |
| **Readable Unicode PDFs generated** | `48` (embedded `Noto Serif Devanagari`) |
| **Canonical records (`structured_records/`)** | `6,851` (`0` schema errors, `0` empty records) |
| **Deduplicated records in `tattva.db`** | `6,763` (`1,362` *Shabdarth* glossary terms) |
| **Hindi cleanliness (`deva_ratio >= 0.5`)** | **`99.91%`** (only `6` English-tribute sections flagged) |

**Encoding diversity handled at the PyMuPDF span level**: `WalkmanChanakya` (`46` PDFs), `KrutiDev` (`35`), `Khalnayak`/`Amar`/`Ajay`/`Agra`/`Krishna` (`16`), `Shree-Lipi` `DV_ME_Shree0700` (`5`), `Standard/English` (`47`), plus `1` Bengali legacy book and `1` image-only scan (`Yog Ramayan.pdf`, `54` pages) isolated for OCR.

---

## Key Features

- **Span-Level Font Routing & Matra Normalization**: Routes every PDF span by `span["font"]`, applies PUA-sentinel fixes (`pkS` → `चौ`) via [`scripts/font_patches.json`](scripts/font_patches.json), and fixes virama-cluster `ि` reordering (`इन्दि्रय` → `इन्द्रिय`).
- **One Schema, Many Parsers**: Unified Pydantic v2 [`ScriptureRecord`](schemas/scripture_record.py) schema (`printed_pages` list, `pdf_pages` list, `work_group_id`, `tradition`, `author`, `commentator`, `parent_discourse_id`, `chunk_index`).
- **Dual Server Modes**:
  - **Desktop / Cloud**: [`server/app.py`](server/app.py) (`FastAPI` + `uvicorn`)
  - **Edge / Mi A2 (Termux)**: [`server/stdlib_server.py`](server/stdlib_server.py) (zero third-party dependencies, `~20 MB` RAM, auto-accelerated `SQLiteVectorStore` + `RRF` fusion)
- **Citation-Locked Chat & Reader UI**: Responsive frontend ([`server/static/index.html`](server/static/index.html), self-hosted fonts in `server/static/fonts/`) with:
  - Distinct **`[AI Explanation]`**, **`[Verse]`**, and **`[Book Commentary]`** cards
  - **Light / Dark** reading theme (follows the device until changed)
  - Clickable citation pills, **Read Surrounding Context** modal, and **शब्दार्थ Glossary** lookup
  - Book & commentator filters + Hinglish → Devanagari query expansion + out-of-scope refusal gate
- **Mi A2 + Cloudflared + Telegram Bot**: One-command Termux launchers ([`deploy/start_mi_a2.sh`](deploy/start_mi_a2.sh) & [`deploy/shortcuts/`](deploy/shortcuts/)) and [`scripts/tunnel_telegram_bot.py`](scripts/tunnel_telegram_bot.py) supporting `/url`, `/status`, and `/ask <question>`.

---

## Evaluation & Quality Gates

Measured on the **30-query Santmat benchmark** ([`eval/santmat_30_queries.json`](eval/santmat_30_queries.json)) using the zero-ML-RAM `SQLite FTS5` + Hinglish replacement + *Shabdarth* glossary baseline ([`eval/baseline_fts5_report.json`](eval/baseline_fts5_report.json)):

| Bucket / Mode | Queries | Hit@5 | Hit@10 | MRR@10 | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **FTS5 Baseline (`ALL`)** | `30` | `0.733` | `0.800` | `0.483` | `0 MB` ML RAM, `30.2 ms` avg |
| **Dense Only (`hinglish-embed-small`)** | `30` | `0.733` | `0.833` | `0.563` | `36 MB` INT8 ONNX, `384-dim` |
| **Hybrid RRF (`FTS5` + Dense)** | `30` | **`0.767`** | **`0.900`** | **`0.579`** | **`+10%` Hit@10, `+0.096` MRR@10** |
| **Hybrid RRF — Hinglish** | `10` | **`0.800`** | **`0.900`** | **`0.603`** | Up from `0.700` Hit@5 |
| **Hybrid RRF — English (`en`)** | `3` | **`1.000`** | **`1.000`** | **`1.000`** | Up from `0.667` |

- **Archaic / variant spellings** ([`eval/refusal_and_variant_tests.json`](eval/refusal_and_variant_tests.json)): **5 / 5 passed** (`पुर्ष`, `पुरुष`, `सतसंग`, `सत्संग`, `विन्दु`).
- **Out-of-scope refusal**: **3 / 4 cleanly refused** (`refused: true`, zero LLM calls).
- **Mi A2 `SQLiteVectorStore` spike** (`384-dim` float32 BLOBs, pure stdlib, zero C extensions): `15.5 ms` insert / `159.8 ms` query for `1,000` vectors on Snapdragon 660.

---

## Repository Layout

```text
Tattva/
├── book_registry.yaml                  # Metadata & parser config for all 49 books
├── corpus_audit.json                   # Empirical font & page audit of MMD_Books
├── schemas/
│   └── scripture_record.py             # Canonical Pydantic v2 ScriptureRecord schema
├── scripts/
│   ├── extract_books.py                # Span-level PDF extractor + Unicode PDF builder
│   ├── font_patches.json               # Targeted legacy font sentinel overrides
│   ├── parse_corpus.py                 # HymnParser & ProseParser -> JSONL + glossary
│   ├── validate_records.py             # Automated Pydantic + garble ingestion gate
│   ├── build_sqlite_index.py           # Builds portable tattva.db (FTS5 + vector tables)
│   ├── eval_retrieval.py               # 30-query Hit@5 / Hit@10 / MRR@10 benchmark
│   ├── ablate_embeddings.py            # Benchmark hinglish-embed-small / BGE-M3
│   └── tunnel_telegram_bot.py          # Cloudflared URL pusher + Telegram /ask bot
├── server/
│   ├── app.py                          # FastAPI backend (Desktop / API)
│   ├── stdlib_server.py                # Zero-dependency backend (Mi A2 / Termux)
│   └── static/index.html               # Mobile-first Dark/Parchment Chat & Reader UI
├── deploy/
│   ├── start_mi_a2.sh                  # Termux launcher (server + tunnel + bot)
│   └── shortcuts/                      # Termux Script Runner / ~/.shortcuts scripts
├── eval/                               # Benchmark queries & JSON evaluation reports
├── .env.example                        # Safe environment template (no secrets)
└── *.md                                # Architecture, Mi A2, and tool evaluation docs
```

---

## Quickstart

### 1. Extraction & Index Build (Laptop)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install pymupdf krutiextract hinlegacy pytesseract pyyaml pydantic fastapi uvicorn

# Place source PDFs in MMD_Books/, then:
python3 scripts/extract_books.py          # Page-wise .txt + readable Unicode PDFs
python3 scripts/parse_corpus.py           # Canonical JSONL + glossary lexicon
python3 scripts/validate_records.py       # Automated quality gate
python3 scripts/build_sqlite_index.py     # Portable tattva.db (FTS5 + vector schema)
python3 scripts/eval_retrieval.py         # Run 30-query retrieval benchmark
```

### 2. Run Locally (Desktop)

```bash
uvicorn server.app:app --host 127.0.0.1 --port 8000 --workers 1
```

Open `http://127.0.0.1:8000` in your browser.

### 3. Deploy to Rooted Android / Xiaomi Mi A2 (Termux + Homedroid)

Copy `tattva.db`, `server/`, `scripts/tunnel_telegram_bot.py`, `deploy/`, and your filled `.env` (from [`.env.example`](.env.example)) to `~/tattva/` on the phone, then:

```bash
pkg install python cloudflared
cd ~/tattva
./deploy/start_mi_a2.sh
```

- Automatically uses `uvicorn` if installed, otherwise launches the zero-dependency `server.stdlib_server` (`~20 MB` RAM).
- Connects to Homedroid's local `llama.cpp` server (`http://127.0.0.1:8090/v1`, recommended `Qwen2.5-1.5B-Instruct-Q4_K_M.gguf` or `Qwen2.5-0.5B-Instruct-Q4_K_M.gguf`).
- Pushes the live `https://*.trycloudflare.com` URL to Telegram and supports `/url`, `/status`, and `/ask <question>`.

---

## AI explanation (optional)

The explanation is written by a local model through any OpenAI-style endpoint (LM Studio, llama.cpp). The model gets the best four passages, cut to 700 characters each and numbered, and must cite them as `[1]`, `[2]`; the screen turns each mark into a link to that page. Settings (environment variables): `TATTVA_LLM_URL`, `TATTVA_LLM_MODEL`, `TATTVA_LLM_TIMEOUT` (180 s), `TATTVA_LLM_MAX_TOKENS` (700), `TATTVA_LLM_PASSAGES` (4), `TATTVA_LLM_CHARS` (700), `TATTVA_LLM_REASONING` (unset; `none` turns thinking off).

Compare models on your own machine with `python scripts/eval_llm.py --models <id> ... --url http://127.0.0.1:1234/v1`. On a laptop with a 4 GB GPU and six dev questions: `qwen/qwen3-4b-2507` answered 6 of 6 in 20 s on average, every answer cited a passage, none quoted words missing from the passages. `google/gemma-4-e4b` took 51 s and left 4 of 6 empty. `qwen/qwen3.5-9b` took about 90 s and spent its token limit on hidden thinking, so it returned nothing. Even the best of them is a small model: it can repeat itself, answer an English question in Hindi, or over-state a passage, which is why the screen labels its text and puts the book passages next to it.

**With [Sarvam AI](https://docs.sarvam.ai)** the explanation comes from `sarvam-105b`, a model trained on Indian languages. Put these in `.env`:

```bash
TATTVA_LLM_URL=https://api.sarvam.ai/v2
TATTVA_LLM_KEY=<your Sarvam key>
TATTVA_LLM_MODEL=sarvam-105b
TATTVA_LLM_REASONING=none
```

On the same six questions it answered 6 of 6 in 0.6 s on average, every answer with a page reference. Without `TATTVA_LLM_REASONING=none` the model spends the whole token limit on thinking and returns nothing. With thinking on and `TATTVA_LLM_MAX_TOKENS=4000` it took 6.4 s, cited pages in 3 of 6, and more often said that the passages do not hold the answer. Unlike a local model, this sends the question and the passages to Sarvam's servers. `scripts/sarvam_test.py` (needs `pip install sarvamai` and `SARVAM_API_KEY`) checks that a key works.

To use the laptop's model from the phone over USB: `adb reverse tcp:1234 tcp:1234`, and start the phone's server with `TATTVA_LLM_URL=http://127.0.0.1:1234/v1`.

## Voice (optional)

Ask by speaking and have the answer or any passage read aloud, through [Sarvam AI](https://docs.sarvam.ai). Put `SARVAM_API_KEY` in `.env` and restart the server; the microphone and **Listen** buttons then appear. Without a key nothing changes.

- **Hearing:** `saaras:v4` writes down questions of up to 30 seconds. Tattva sends 38 Santmat terms along as hints. In a test of eight spoken questions these corrected three, for example `दृष्टियों` to `दृष्टियोग`; an occasional term is still split (`नाद अनुसंधान`).
- **Reading:** `bulbul:v4-flash` with a Hindi devotional voice. Sound starts in under a second because the server passes it on as it arrives. Reference marks and verse numbers are left out.
- **A question asked aloud is answered aloud.**

The browser gives the microphone only to `https://` pages and to `127.0.0.1`. Recordings and the text being read go to Sarvam's servers. Anyone who can open your server can use its Sarvam credits, so share a tunnel address only with people you trust. The code is in [`server/sarvam.py`](server/sarvam.py).

## Screen on GitHub Pages (optional)

GitHub Pages can only host static files, so it hosts the **screen** and never the books. The page asks for the address of your own Tattva server (for example the Cloudflare tunnel URL of the Mi A2) and talks to it from the browser.

1. In the repo, open **Settings → Pages** and set **Source** to **GitHub Actions**. Each push that changes `server/static/` then publishes the screen to `https://<user>.github.io/Tattva/`.
2. Start the server so it accepts that page:

```bash
TATTVA_CORS_ORIGINS=https://<user>.github.io .venv/bin/python -m server.stdlib_server
```

3. Open the Pages address, choose **Connect a server** and paste the server's `https://` address.

`TATTVA_CORS_ORIGINS` takes a comma-separated list of page addresses; without it the server accepts only its own page. Anyone who has your server's address can search your library, so share the tunnel address only with people you trust. Preview the build with `scripts/build_pages.sh`, which writes `_site/`.

## Embedding Ablation (Optional Dense Vectors)

```bash
pip install sentence-transformers numpy
python3 scripts/ablate_embeddings.py --model rahul27474/hinglish-embed-small
python3 scripts/ablate_embeddings.py --model BAAI/bge-m3 --write-db
```

> **Rule**: Always use the **exact same embedding model** for both indexing and query vectors.

---

## Documentation

- [**FINDINGS_AND_RAG_ARCHITECTURE.md**](FINDINGS_AND_RAG_ARCHITECTURE.md) — Empirical audit, edge cases, canonical schema, and RAG architecture.
- [**MI_A2_DEPLOYMENT_ANALYSIS.md**](MI_A2_DEPLOYMENT_ANALYSIS.md) — Rooted Xiaomi Mi A2 + Homedroid + Termux deployment analysis.
- [**MI_A2_QUICKSTART.md**](MI_A2_QUICKSTART.md) — Concise Mi A2 setup and recommended quantized GGUF models.
- [**VECTOR_DB_AND_EMBEDDING_EVAL.md**](VECTOR_DB_AND_EMBEDDING_EVAL.md) — Embedding models, `bionic`/`glibc` caveats, and edge vector DB evaluation.
- [**EXTERNAL_TOOLS_EVALUATION.md**](EXTERNAL_TOOLS_EVALUATION.md) — Assessment of external RAG templates and `ViuMini-Dense-360M`.

---

## Security & Secrets Hygiene

- Never commit `.env`, `.telegram_chat_id`, `current_tunnel_url.txt`, `tattva.db`, or source PDFs (`MMD_Books/`). All are excluded in [`.gitignore`](.gitignore).
- Keep Telegram bot tokens exclusively in `.env` (`chmod 600`).
