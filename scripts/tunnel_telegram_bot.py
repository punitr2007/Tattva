#!/usr/bin/env python3
"""
Cloudflared Quick-Tunnel Runner + @imsinsightBot Telegram Companion
------------------------------------------------------------------
- Loads .env automatically (zero external dependencies)
- Runs `cloudflared tunnel --url http://127.0.0.1:8000`
- Captures the live https://*.trycloudflare.com URL and pushes it to Telegram
- Auto-learns your TELEGRAM_CHAT_ID on first /start or /url if not set in .env
- Supports /url, /status, and /ask <question> (queries local Tattva API)
"""

import argparse
import json
import os
import re
import subprocess
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def load_dotenv(env_path: Path):
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


load_dotenv(BASE_DIR / ".env")

BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
TARGET_PORT = os.environ.get("TATTVA_PORT", "8000")
CLOUDFLARED_BIN = os.environ.get("CLOUDFLARED_BIN", "cloudflared")
URL_FILE = BASE_DIR / "current_tunnel_url.txt"
CHAT_ID_FILE = BASE_DIR / ".telegram_chat_id"

TRYCF_RE = re.compile(r"https://(?!api\.trycloudflare\.com)[a-zA-Z0-9\-]+\.trycloudflare\.com")

saved_cid = CHAT_ID_FILE.read_text(encoding="utf-8").strip() if CHAT_ID_FILE.exists() else ""
state = {
    "url": URL_FILE.read_text(encoding="utf-8").strip() if URL_FILE.exists() else None,
    "updated_at": None,
    "chat_id": os.environ.get("TELEGRAM_CHAT_ID", "").strip() or saved_cid,
}


def tg_call(method: str, params: dict) -> dict:
    if not BOT_TOKEN:
        return {}
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/{method}"
    data = urllib.parse.urlencode(params).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        print(f"[TG ERROR] {method}: {exc}")
        return {}


def send_tg(text: str, chat_id: str = ""):
    cid = chat_id or state["chat_id"]
    if cid:
        tg_call("sendMessage", {"chat_id": cid, "text": text[:4000]})


def query_local_tattva(q: str) -> str:
    payload = json.dumps({"query": q, "top_k": 3, "use_llm": True}).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{TARGET_PORT}/api/query",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        parts = []
        if data.get("ai_explanation"):
            parts.append(f"[AI Explanation]\n{data['ai_explanation'][:900]}")
        for c in (data.get("citations") or [])[:2]:
            pages = ", ".join((c.get("printed_pages") or [])[:3])
            hdr = f"{c['book_title']} (pp. {pages})"
            body = (c.get("verse_text") or c.get("commentary") or "").strip()[:550]
            parts.append(f"[{hdr}]\n{body}")
        return "\n\n".join(parts) or "No matching passages found."
    except Exception as exc:
        return f"Local Tattva API unavailable: {exc}"


def telegram_poller():
    if not BOT_TOKEN:
        print("[WARN] TELEGRAM_BOT_TOKEN not set; Telegram bot disabled.")
        return
    offset = 0
    while True:
        res = tg_call("getUpdates", {"timeout": 25, "offset": offset})
        for upd in res.get("result", []):
            offset = upd["update_id"] + 1
            msg = upd.get("message", {})
            cid = str(msg.get("chat", {}).get("id", ""))
            txt = (msg.get("text") or "").strip()
            if not cid or not txt:
                continue

            # Auto-bind first authorized chat if TELEGRAM_CHAT_ID wasn't configured
            if not state["chat_id"]:
                state["chat_id"] = cid
                CHAT_ID_FILE.write_text(cid + "\n", encoding="utf-8")
                print(f"[INFO] Bound TELEGRAM_CHAT_ID={cid} -> {CHAT_ID_FILE}")
            elif cid != state["chat_id"]:
                continue

            if txt.startswith("/start") or txt.startswith("/url"):
                u = state["url"] or "Tunnel not started yet (or running locally)."
                send_tg(
                    f"Tattva Live URL:\n{u}\nUpdated: {state['updated_at'] or 'N/A'}\n\n"
                    "Commands:\n/url — latest Cloudflared URL\n/status — server status\n/ask <question> — search scriptures",
                    cid,
                )
            elif txt.startswith("/status"):
                send_tg(
                    f"Tattva Status:\nURL: {state['url'] or 'N/A'}\nUpdated: {state['updated_at'] or 'N/A'}\nChat ID: {cid}",
                    cid,
                )
            elif txt.startswith("/ask "):
                q = txt[5:].strip()
                if q:
                    send_tg(query_local_tattva(q), cid)
        time.sleep(1)


def run_tunnel_loop():
    while True:
        print(f"[INFO] Starting {CLOUDFLARED_BIN} -> http://127.0.0.1:{TARGET_PORT}")
        proc = subprocess.Popen(
            [CLOUDFLARED_BIN, "tunnel", "--url", f"http://127.0.0.1:{TARGET_PORT}"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        for line in proc.stdout:
            print(line, end="")
            m = TRYCF_RE.search(line)
            if m:
                new_url = m.group(0)
                if new_url != state["url"]:
                    state["url"] = new_url
                    state["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                    URL_FILE.write_text(new_url + "\n", encoding="utf-8")
                    send_tg(f"Tattva Tunnel Online:\n{new_url}")
        proc.wait()
        print("[WARN] cloudflared exited; restarting in 5s...")
        time.sleep(5)


def main():
    parser = argparse.ArgumentParser(description="Tattva Cloudflared + Telegram URL bot")
    parser.add_argument("--bot-only", action="store_true", help="Run only Telegram bot without spawning cloudflared.")
    args = parser.parse_args()

    if args.bot_only:
        print("[INFO] Running Telegram poller only (--bot-only)...")
        telegram_poller()
    else:
        t = threading.Thread(target=telegram_poller, daemon=True)
        t.start()
        run_tunnel_loop()


if __name__ == "__main__":
    main()
