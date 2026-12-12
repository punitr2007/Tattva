#!/data/data/com.termux/files/usr/bin/bash
set -u
export PREFIX=/data/data/com.termux/files/usr
export PATH="$PREFIX/bin:$PATH"
HOME_DIR=/data/data/com.termux/files/home
APP_DIR="$HOME_DIR/tattva"
LOG_SERVER="$APP_DIR/tattva_server.log"
LOG_BOT="$APP_DIR/tattva_tunnel.log"

cd "$APP_DIR" || { echo "[!] Missing $APP_DIR"; exit 1; }
if [ -f ".env" ]; then
  set -a; source ".env"; set +a
fi
PORT="${TATTVA_PORT:-8000}"

echo "=========================================="
echo " Starting Tattva Scripture RAG (Mi A2)"
echo "=========================================="

# 1. Start Tattva HTTP server (uvicorn if installed, else zero-dep stdlib)
if pgrep -f "server\.stdlib_server|server\.app:app" > /dev/null; then
  echo "[i] Tattva server is already running."
else
  echo "[+] Launching Tattva server on 127.0.0.1:${PORT}..."
  if python3 -c "import fastapi, uvicorn" 2>/dev/null; then
    nohup uvicorn server.app:app --host 127.0.0.1 --port "$PORT" --workers 1 > "$LOG_SERVER" 2>&1 &
  else
    nohup python3 -u -m server.stdlib_server > "$LOG_SERVER" 2>&1 &
  fi
fi

for i in $(seq 1 15); do
  if python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${PORT}/api/health', timeout=2)" 2>/dev/null; then
    echo "[✓] Local server healthy on http://127.0.0.1:${PORT}"
    break
  fi
  sleep 0.5
done

# 2. Start Cloudflared + @Tattvasach_bot companion
if pgrep -f "scripts/tunnel_telegram_bot\.py" > /dev/null; then
  echo "[i] Tunnel + @Tattvasach_bot is already running."
else
  echo "[+] Launching Cloudflared tunnel + @Tattvasach_bot..."
  rm -f "$APP_DIR/current_tunnel_url.txt"
  nohup python3 -u scripts/tunnel_telegram_bot.py > "$LOG_BOT" 2>&1 &
fi

# 3. Wait up to 15s for the live trycloudflare.com URL
LIVE_URL=""
for i in $(seq 1 30); do
  if [ -f "$APP_DIR/current_tunnel_url.txt" ]; then
    LIVE_URL="$(cat "$APP_DIR/current_tunnel_url.txt" | tr -d '[:space:]')"
    if [ -n "$LIVE_URL" ]; then break; fi
  fi
  sleep 0.5
done

echo "------------------------------------------"
if [ -n "$LIVE_URL" ]; then
  echo "[✓] Public URL: $LIVE_URL"
else
  echo "[!] Tunnel URL still initializing. Check $LOG_BOT"
fi
echo "[i] Telegram Bot: https://t.me/Tattvasach_bot (/url, /status, /ask)"
echo "=========================================="
