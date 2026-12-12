# Tattva on Xiaomi Mi A2 — Quickstart & Best Embedded Models

## 1. Best Embedded / Local Models for Mi A2 (4 GB RAM, Snapdragon 660)

| Role | Recommended Model | Size / RAM | Why It Fits Mi A2 |
| :--- | :--- | :---: | :--- |
| **Local Chat / Synthesis (via Homedroid `llama.cpp` on port `8090`)** | **`Qwen2.5-1.5B-Instruct-Q4_K_M.gguf`** *(Top Pick)* | ~1.1 GB file / **~1.5 GB RAM** | Best Hindi/Devanagari + English instruction-following & JSON `cited_ids` adherence at 1.5B scale. |
| **Alternative Local Chat** | **`gemma-2-2b-it-Q4_K_M.gguf`** | ~1.6 GB file / **~2.0 GB RAM** | Strong Hindi fluency; keep FastAPI at `--workers 1` and enable root `zram` on 4 GB RAM. |
| **Retrieval (On-Device, 0 ML RAM)** | **SQLite `FTS5` + *Shabdarth* Glossary Expansion** | **0 MB extra RAM** | Instantaneous (<20 ms) exact Hindi/Sanskrit/hymn-number lookup in `tattva.db`. |
| **Optional Dense Vectors (Same-Model Only)** | **`multilingual-e5-small` INT8 ONNX** *(if embedded on both laptop & phone)* | ~120 MB RAM | Only use if you embed *both* `tattva.db` and queries with `multilingual-e5-small` (never mix with `bge-m3` vectors!). |

---

## 2. Files to Copy to Mi A2 (via Homedroid Syncthing or `scp`)

Copy these from `/home/punit/Local_Codebase/Projects/Ideas/Tattva/` to `~/tattva/` on your Mi A2:
- `tattva.db` (~94 MB — all 6,763 structured records, FTS5 index, and 1,362 glossary terms)
- `server/` (`app.py` + `static/index.html`)
- `scripts/tunnel_telegram_bot.py`
- `deploy/start_mi_a2.sh`
- `.env` (contains your `TELEGRAM_BOT_TOKEN`; never commit `.env` to git)

---

## 3. Running on Mi A2 (Termux)

```bash
# 1. Install lightweight Python server deps in Termux
pkg install python cloudflared
pip install fastapi uvicorn

# 2. One-command launcher (starts FastAPI --workers 1 + Cloudflared + @imsinsightBot)
cd ~/tattva
./deploy/start_mi_a2.sh
```

### Using `@imsinsightBot` in Telegram
- Send `/start` or `/url` once to `@imsinsightBot`—the bot automatically binds and saves your `chat_id` into `.telegram_chat_id` if `TELEGRAM_CHAT_ID` is blank in `.env`.
- Whenever `cloudflared` starts or reconnects, the bot pushes the new `https://*.trycloudflare.com` URL to your Telegram chat.
- Commands: `/url` (latest live link), `/status` (tunnel + chat ID status), and `/ask <question>` (query Tattva scriptures directly from Telegram).
- *(Tip: If you own a domain on Cloudflare, you can instead configure a **Cloudflare Named Tunnel** in Homedroid's dashboard for a permanent URL.)*
