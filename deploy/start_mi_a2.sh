#!/data/data/com.termux/files/usr/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT_DIR"

if [ -f ".env" ]; then
  set -a
  source ".env"
  set +a
fi

PORT="${TATTVA_PORT:-8000}"

cleanup() {
  echo "[INFO] Stopping Tattva services..."
  kill "${API_PID:-0}" "${BOT_PID:-0}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "[INFO] Starting Tattva server on 127.0.0.1:${PORT}..."
if python3 -c "import fastapi, uvicorn" 2>/dev/null; then
  uvicorn server.app:app --host 127.0.0.1 --port "$PORT" --workers 1 &
else
  python3 -u -m server.stdlib_server &
fi
API_PID=$!

sleep 2
echo "[INFO] Starting Cloudflared + Telegram bot..."
python3 -u scripts/tunnel_telegram_bot.py &
BOT_PID=$!

wait "$API_PID" "$BOT_PID"
