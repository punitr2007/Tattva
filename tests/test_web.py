import json
import sqlite3
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from server import stdlib_server as s


class WebTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "static" / "fonts").mkdir(parents=True)
        (root / "static" / "fonts" / "a.woff2").write_bytes(b"font")
        (root / "secret.txt").write_text("secret")
        conn = sqlite3.connect(root / "t.db")
        conn.execute("CREATE TABLE records (record_id, book_id, book_title, commentator, status)")
        conn.executemany(
            "INSERT INTO records VALUES (?, ?, ?, ?, ?)",
            [("1", "b", "Book", "A", "primary"), ("2", "b", "Book", "B", "primary"),
             ("3", "b", "Book", "B", "primary"), ("4", "b", "Book", "B", "variant")],
        )
        conn.commit()
        conn.close()
        for name, value in (("STATIC_DIR", root / "static"), ("DB_PATH", root / "t.db")):
            patcher = mock.patch.object(s, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        server = ThreadingHTTPServer(("127.0.0.1", 0), s.TattvaHandler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.base = f"http://127.0.0.1:{server.server_port}"

    def get(self, path, origin=None):
        req = urllib.request.Request(self.base + path, headers={"Origin": origin} if origin else {})
        return urllib.request.urlopen(req, timeout=5)

    def preflight(self, origin):
        req = urllib.request.Request(
            self.base + "/api/query", method="OPTIONS",
            headers={"Origin": origin, "Access-Control-Request-Method": "POST",
                     "Access-Control-Request-Headers": "content-type",
                     "Access-Control-Request-Private-Network": "true"},
        )
        return urllib.request.urlopen(req, timeout=5)

    def test_serves_static_font(self):
        res = self.get("/static/fonts/a.woff2")
        self.assertEqual(res.read(), b"font")
        self.assertEqual(res.headers["Content-Type"], "font/woff2")

    def test_static_cannot_leave_its_folder(self):
        for path in ("/static/../secret.txt", "/static/%2e%2e/secret.txt", "/static/fonts", "/static/none"):
            with self.assertRaises(urllib.error.HTTPError) as err:
                self.get(path)
            self.assertEqual(err.exception.code, 404, path)

    def test_root_with_query_string_serves_page(self):
        (s.STATIC_DIR / "index.html").write_text("page")
        self.assertEqual(self.get("/?q=x").read(), b"page")

    def test_filters_count_primary_passages_by_author(self):
        data = json.load(self.get("/api/filters"))
        self.assertEqual(data["commentator_counts"], [["B", 2], ["A", 1]])

    def test_no_cors_headers_unless_configured(self):
        res = self.get("/api/filters", origin="https://me.github.io")
        self.assertIsNone(res.headers["Access-Control-Allow-Origin"])

    def test_allowed_origin_is_echoed_and_others_are_not(self):
        with mock.patch.object(s, "CORS_ORIGINS", {"https://me.github.io"}):
            ok = self.get("/api/filters", origin="https://me.github.io")
            self.assertEqual(ok.headers["Access-Control-Allow-Origin"], "https://me.github.io")
            self.assertEqual(ok.headers["Vary"], "Origin")
            other = self.get("/api/filters", origin="https://evil.example")
            self.assertIsNone(other.headers["Access-Control-Allow-Origin"])

    def test_preflight_allows_json_post_from_allowed_origin(self):
        with mock.patch.object(s, "CORS_ORIGINS", {"https://me.github.io"}):
            res = self.preflight("https://me.github.io")
        self.assertEqual(res.status, 204)
        self.assertEqual(res.headers["Access-Control-Allow-Origin"], "https://me.github.io")
        self.assertIn("POST", res.headers["Access-Control-Allow-Methods"])
        self.assertIn("Content-Type", res.headers["Access-Control-Allow-Headers"])
        self.assertEqual(res.headers["Access-Control-Allow-Private-Network"], "true")

    def test_preflight_from_unknown_origin_gets_no_permission(self):
        with mock.patch.object(s, "CORS_ORIGINS", {"https://me.github.io"}):
            res = self.preflight("https://evil.example")
        self.assertIsNone(res.headers["Access-Control-Allow-Origin"])

    def test_star_allows_any_origin(self):
        with mock.patch.object(s, "CORS_ORIGINS", {"*"}):
            res = self.get("/api/filters", origin="https://anything.example")
        self.assertEqual(res.headers["Access-Control-Allow-Origin"], "https://anything.example")


if __name__ == "__main__":
    unittest.main()
