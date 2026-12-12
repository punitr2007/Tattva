# Evaluation of External RAG Projects & Packages for Tattva

> **Context**: Assessment of 9 external GitHub repositories and PyPI packages against Tattva's actual requirements—legacy-font Hindi/Bengali PDFs, hymn-level structured records, cross-lingual retrieval (`BGE-M3` + Devanagari BM25 + `bge-reranker-v2-m3`), and ID-grounded zero-hallucination citations.

---

## Summary Verdict Table

| Project / Package | Verdict | Role in Tattva |
| :--- | :--- | :--- |
| **`Yigtwxx/awesome-rag-production`** | **Reference Only** | Architecture & production pitfalls guide (ingest, hybrid retrieval, eval, caching). |
| **`j-wang/knowledge-agent-template`** | **Useful Pattern (Hybrid)** | Filesystem-first (`grep`/`cat`) lookup over our 7,250 `page_XXXX.txt` files for exact Hindi/hymn-number queries; **cannot** replace `BGE-M3` for English/Hinglish → Hindi semantic search. |
| **`Shivay00001/ai-rag-enterprise-knowledge-base`** | **Reference Only** | Clean FastAPI + pure-Python Okapi BM25 + strict refusal pattern; needs Devanagari tokenization (`।`/`॥`, NFC, nukta) if adapted. |
| **`zenml-io/template-rag`** | **Skip for Now** | Heavy MLOps orchestration (ZenML/Copier). Premature until retrieval evaluation (Phase 4) is stable. |
| **`jadenitishraj/Agent-langchain-rag-mcp-tools-boilerplate`** | **Skip for Now** | LangChain/LangGraph + MCP boilerplate adds abstraction overhead before retrieval fidelity is proven. Expose Tattva as an MCP server *after* Phase 4. |
| **`ragstack-core`** | **Skip** | Opinionated LangChain + CassIO/Astra stack; conflicts with Tattva's Qdrant + `BGE-M3` + `bge-reranker-v2-m3` architecture. |
| **`create-ai-project`** | **Skip** | Generic Python CLI scaffolder; Tattva already has a domain-specific layout (`extracted_pages/`, `readable_pdfs/`, `scripts/`). |
| **`superTay/Streamlit-Chatbot-SaaS`** | **Unverified / Skip** | Not found in public GitHub index (private/renamed/deleted). A custom ~100-line Streamlit UI tailored to `[Verse]` / `[Book Commentary]` / `[AI Explanation]` blocks is better. |
| **`Zekiog/rag-project`** | **Unverified / Skip** | Not found in public GitHub index (private/renamed/deleted). |

---

## Detailed Analysis

### 1. Useful as References / Patterns
- **[`Yigtwxx/awesome-rag-production`](https://github.com/Yigtwxx/awesome-rag-production)**:
  - **What it is**: A curated catalog of production RAG components, vector-DB sizing, hybrid retrieval, reranking, evaluation, and failure modes.
  - **How to use it**: Consult it for **Phase 4–5** decisions (Qdrant tuning, reranker latency, evaluation harnesses, semantic caching). Do not use its generic PDF parsers (`Docling`/`Marker`) for `MMD_Books`, because they do not decode 8-bit `WalkmanChanakya`/`KrutiDev`/`DV_ME_Shree0700` fonts.
- **[`j-wang/knowledge-agent-template`](https://github.com/j-wang/knowledge-agent-template)**:
  - **What it is**: A file-system knowledge agent that skips vector DBs and uses `grep`, `find`, and `cat` in a sandbox.
  - **How it applies to Tattva**: Because Tattva now has **7,250 clean UTF-8 `page_XXXX.txt` files** in [`extracted_pages/`](file:///home/punit/Local_Codebase/Projects/Ideas/Tattva/extracted_pages), a `ripgrep`-based exact-match tool is genuinely useful as a **companion tool** for exact Devanagari phrases or hymn numbers. However, it fails on cross-lingual queries (e.g., English/Hinglish query → Hindi verse), so `BGE-M3` + Qdrant remains mandatory.
- **[`Shivay00001/ai-rag-enterprise-knowledge-base`](https://github.com/Shivay00001/ai-rag-enterprise-knowledge-base)**:
  - **What it is**: A minimalist FastAPI RAG API (~11 KB) using pure-Python Okapi BM25 with strict anti-hallucination refusal (503 when context/key is missing).
  - **How it applies to Tattva**: Good blueprint for keeping the serving API thin and strict, though BM25 must be customized for Devanagari (`।`/`॥` stripping, NFC + nukta normalization).

### 2. Not Recommended for Tattva's Core Pipeline
- **`zenml-io/template-rag`**, **`jadenitishraj/Agent-langchain-rag-mcp-tools-boilerplate`**, **`ragstack-core`**, and **`create-ai-project`**:
  - None of these address Tattva's actual bottlenecks (legacy Hindi font decoding, 2-up page splitting, hymn-level schema, Devanagari BM25, or ID-grounded verbatim quoting).
  - Introducing LangChain/ZenML/CassIO wrappers early obscures retrieval debugging and locks you out of clean `BGE-M3` dense+sparse + `bge-reranker-v2-m3` control.
- **`superTay/Streamlit-Chatbot-SaaS`** & **`Zekiog/rag-project`**:
  - Not found in the public GitHub index during verification (likely private, renamed, or deleted). For Phase 5 UI, build a small, purpose-built Streamlit or FastAPI+React UI that renders `[Verse]`, `[Book Commentary]`, and `[AI Explanation]` blocks directly from `structured_records/*.jsonl`.

---

## Bottom Line
Keep Tattva **lean and custom** around:
1. [`extract_books.py`](file:///home/punit/Local_Codebase/Projects/Ideas/Tattva/scripts/extract_books.py) (PyMuPDF span-level decoding + `krutiextract`)
2. Canonical `structured_records/*.jsonl` + `book_registry.yaml`
3. **Qdrant** (`BGE-M3` dense + sparse + Devanagari-normalized BM25) + **`bge-reranker-v2-m3`**
4. **Thin FastAPI / Streamlit layer** with ID-grounded quote injection (optionally wrapped as an MCP server *after* Phase 4 retrieval evaluation passes).

---

## 3. Evaluation of `ViuAI/ViuMini-Dense-360M` & `data/processed_spiritual`

- **Source**: [`ViuAI/ViuMini-Dense-360M`](https://huggingface.co/ViuAI/ViuMini-Dense-360M) (`data/processed_spiritual`)
- **What it is**:
  - **`ViuMini-Dense-360M`**: A ~366.6M-parameter dense transformer SLM (32 layers, GQA, 48k Devanagari+English vocab) trained on Hindi, Hinglish, English, and Indic cultural/spiritual texts (Sanatan Dharma, Gita, Ramayana).
  - **`data/processed_spiritual`**: Preprocessed spiritual text data used for pretraining/fine-tuning that SLM.

| Component | Verdict for Tattva | Reasoning |
| :--- | :--- | :--- |
| **`ViuMini-Dense-360M` (Model)** | **Skip for Core RAG Generation** | At 360M parameters, it is too small for reliable strict `record_id` citation selection and grounded synthesis. Also, pretraining on general Gita/Ramayana corpora risks leaking outside knowledge into Santmat-specific answers. Only consider it if you later want a tiny offline Hinglish→Hindi query helper. |
| **`data/processed_spiritual` (Dataset)** | **Format Reference Only (Do Not Mix Unfiltered)** | Useful to inspect as a reference for Devanagari text cleaning/formatting. **Do not** index it into `MMD_Books` directly—if you ever add external Gita/Ramayana texts later, isolate them via `tradition` / `book_id` / `commentator` metadata in `book_registry.yaml` so Santmat sources remain strictly separated. |

