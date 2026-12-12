#!/data/data/com.termux/files/usr/bin/bash
export PREFIX=/data/data/com.termux/files/usr
export PATH="$PREFIX/bin:$PATH"

echo "=========================================="
echo " Stopping Tattva Scripture RAG on Mi A2..."
echo "=========================================="
pkill -f "cloudflared tunnel --url http://127.0.0.1:8000" 2>/dev/null && echo "[✓] Stopped Tattva Cloudflared tunnel."
pkill -f "scripts/tunnel_telegram_bot.py" 2>/dev/null && echo "[✓] Stopped @Tattvasach_bot."
pkill -f "server.stdlib_server" 2>/dev/null && echo "[✓] Stopped Tattva stdlib server."
pkill -f "server.app:app" 2>/dev/null && echo "[✓] Stopped Tattva FastAPI server."
echo "Done (MathStudio services left untouched)."
echo "=========================================="
