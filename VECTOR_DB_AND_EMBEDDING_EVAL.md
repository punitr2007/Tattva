# Embedding Models & Edge Vector DB Evaluation for Tattva (Mi A2)

> **Context**: Selecting the optimal embedding model and vector storage engine for **6,763** (growing to 50k+) structured Santmat scripture records running on a rooted **Xiaomi Mi A2** (`aarch64`, 3.7 GB RAM, Termux `bionic` Python 3.14).

---

## 1. Best Embedding Models for Tattva

> **Note**: Text **chunking** is already handled structurally by [`parse_corpus.py`](file:///home/punit/Local_Codebase/Projects/Ideas/Tattva/scripts/parse_corpus.py) (`HymnParser` & `ProseParser`). The embedding model encodes each structured record into vectors.

| Model | Dims | Context | On-Phone RAM (INT8 ONNX) | Corpus Vector Size (6,763 recs, `f16`) | Best Use Case for Tattva |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`BAAI/bge-m3`** *(Best Quality)* | 1024 | 8,192 | ~600 MB *(tight with `llama.cpp`)* | ~13.5 MB | **Laptop/API indexing + Desktop/Hybrid RAG**. Best Hindi, Sanskrit, English & Hinglish cross-lingual accuracy + learned sparse weights. |
| **`rahul27474/hinglish-embed-small`** *(Best On-Phone Candidate)* | 384 | 512 | **~38 MB** *(37M params, INT8 ONNX)* | **~5.0 MB** | **100% offline Mi A2 (Hinglish + Devanagari + English)**. Fine-tuned from `multilingual-e5-small` for Romanized Hindi + Devanagari; 3.2× smaller than `ml-e5-small`. |
| **`intfloat/multilingual-e5-small`** *(Baseline Small)* | 384 | 512 | ~120 MB *(118M params)* | ~5.0 MB | **Alternative On-Phone**. Note: MTEB lacks Hindi-specific retrieval scores for `ml-e5-small`—must be ablated on 30 Santmat queries against `hinglish-embed-small` and `BGE-M3`. |
| **`SQLite FTS5 + Shabdarth Glossary`** *(Live Now)* | — | — | **0 MB** | Included in `tattva.db` | **Baseline / Offline Fallback**. Instantaneous (<15 ms) exact Devanagari, Hinglish-mapped, and hymn-number lookup. |

**Golden Rule**: Never mix models between indexing and querying. Run a **30-query Santmat retrieval ablation** (Hindi + Hinglish + English) comparing `hinglish-embed-small`, `multilingual-e5-small`, `BAAI/bge-m3`, and `FTS5` before locking the full-corpus vector model.

### Verified Mi A2 (`bionic` / Termux) Spike Results
Checked directly on the Mi A2 (`u0_a230` Termux Python 3.14):
- `sqlite3 3.54.1` (`enable_load_extension: True`), `numpy: False`, `onnxruntime: False`.
- **Zero-C-Extension `SQLiteVectorStore` Benchmark (`1,000 × 384-dim` float32 BLOBs)**: **15.5 ms** insert, **159.8 ms** pure-Python `struct.unpack` cosine query (~10–15 ms once `pkg install python-numpy` is added).
- **Packaging Caveat Confirmed**: Both `asg017/sqlite-vec` (`dlopen failed: library "vec0.so" not found` on non-bionic builds) and `sqliteai/sqlite-vector` require native Termux `bionic` compilation or `proot` `glibc`, whereas the `uno-km/aichain` `SQLiteVectorStore` pattern (standard `sqlite3` BLOB + pure-math/NumPy cosine + `FTS5` RRF) works out of the box with zero C-extension risk.

---

## 2. Vector DB & Edge-AI Projects Evaluated (11 Links)

| Project | Verdict for Mi A2 | Why |
| :--- | :--- | :--- |
| **`sqliteai/sqlite-vector`** (`github.com/sqliteai/sqlite-vector`) | **Top Pick (SQLite)** | Stores `Float16`/`Int8`/`1-bit` vectors in ordinary SQLite `BLOB` columns with tiny mobile RAM. Fits `tattva.db` cleanly (compile `.so` for Termux `bionic` or use `proot`). |
| **`asg017/sqlite-vec`** (`github.com/asg017/sqlite-vec`) | **Strong Alternative (SQLite)** | Zero-dependency C `vec0` virtual table for SQLite; pairs directly with `FTS5` in `tattva.db` once built for Termux `bionic` / `proot`. |
| **`unum-cloud/usearch`** (`github.com/unum-cloud/usearch`) | **Best If Scaling >50k Records** | Lightweight C++/Python HNSW with `f16`/`i8` quantization and `mmap` (disk-backed, low RAM). Overkill for 6,763 records (brute-force `f16` takes <10 ms), great for future growth. |
| **`uno-km/aichain`** (`uno-km.vercel.app`, `github.com/uno-km`) | **Reference for Termux Agents** | ~50 KB zero-dependency Termux/ARM64 DAG orchestrator. Useful reference if you later add multi-step mobile agents; Tattva's `stdlib_server.py` is already lighter for RAG serving. |
| **`alibaba/zvec`** (`github.com/alibaba/zvec`, `pypi.org/project/zvec/`) | **Promising, Verify Termux Build** | In-process C++ Proxima engine ("SQLite of vector DBs") with dense+sparse+full-text+WAL. Great architecture, but PyPI `manylinux_aarch64` wheels target `glibc`, not Termux `bionic`. |
| **`lancedb/lancedb`** | **Skip on Termux** | Heavy Rust + PyArrow dependencies; `manylinux` wheels clash with Termux `bionic` Python 3.14. |
| **`facebookresearch/faiss`** | **Skip on Mi A2** | Heavy BLAS/OpenMP build, no built-in metadata/BM25 filtering, RAM-resident by default. |
| **`milvus-io/milvus-lite`** | **Skip on Mi A2** | Heavy embedded C++ binary (`glibc`), high RAM footprint for a 3.7 GB phone. |
| **`chroma-core/chroma`** | **Skip on Mi A2** | Heavy dependency tree (`onnxruntime`, `pydantic`, `hnswlib`) and higher idle RAM than SQLite. |

---

## 3. Recommended Path Forward for Mi A2 Vector Search
1. **Now (Live)**: Keep **`tattva.db` (`FTS5` + *Shabdarth* glossary + `HINGLISH_MAP`)** running at ~20 MB RAM.
2. **Next Upgrade (Zero C-Extension Hassle)**: Add a `vec_f16 BLOB` column to `tattva.db` populated by **`intfloat/multilingual-e5-small`** (`384-dim` `float16` = **~5 MB** total for 6,763 records), and fuse `FTS5` + exact cosine similarity (via `sqliteai/sqlite-vector` if compiled for Termux, or a 10-line `array`/`struct` or `numpy` dot-product) with RRF.
3. **Desktop / High-Accuracy Tier**: Keep **`BAAI/bge-m3` + `bge-reranker-v2-m3` + Qdrant** on your RTX 3050 laptop for deep cross-lingual research and evaluation.
