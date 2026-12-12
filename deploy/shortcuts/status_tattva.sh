#!/data/data/com.termux/files/usr/bin/bash
export PREFIX=/data/data/com.termux/files/usr
export PATH="$PREFIX/bin:$PATH"
APP_DIR=/data/data/com.termux/files/home/tattva
PORT="${TATTVA_PORT:-8000}"

echo "=========================================="
echo " Tattva Scripture RAG — Status"
echo "=========================================="
if pgrep -f "server\.stdlib_server|server\.app:app" > /dev/null; then
  echo "[✓] Server: RUNNING (127.0.0.1:${PORT})"
else
  echo "[✗] Server: STOPPED"
fi

if pgrep -f "scripts/tunnel_telegram_bot\.py" > /dev/null; then
  echo "[✓] Tunnel + @Tattvasach_bot: RUNNING"
else
  echo "[✗] Tunnel + @Tattvasach_bot: STOPPED"
fi

HEALTH="$(python3 -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:${PORT}/api/health', timeout=3).read().decode())" 2>/dev/null)"
if [ -n "$HEALTH" ]; then
  echo "[i] Health: $HEALTH"
fi

if [ -f "$APP_DIR/current_tunnel_url.txt" ]; then
  echo "[i] Live URL: $(cat "$APP_DIR/current_tunnel_url.txt")"
fi
echo "=========================================="
