"""Read-only preferred-horse feed for the running 256 dashboard.

The live dashboard process already owns the trainer. This process only reads
committed files and must not launch, pause, or write training state.
"""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import dashboard as feed_dashboard

ORIGIN = "http://127.0.0.1:18769"
PORT = 8771


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def do_GET(self):
        if self.client_address[0] != "127.0.0.1" or self.path.split("?", 1)[0] != "/api/preferred":
            self._send(403 if self.client_address[0] != "127.0.0.1" else 404,
                       {"ok": False, "error": "Loopback preferred feed only"})
            return
        try:
            payload = feed_dashboard.preferred_snapshot(feed_dashboard.DEFAULT_ROOT)
        except (OSError, AttributeError, IndexError, KeyError, TypeError, ValueError, EOFError,
                OverflowError, RecursionError) as exc:
            payload = {"status": "unavailable", "error": str(exc), "cohorts": None, "race_history": []}
        self._send(200, payload)

    def _send(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        origin = self.headers.get("Origin")
        if origin in (ORIGIN, "http://127.0.0.1:8769"):
            self.send_header("Access-Control-Allow-Origin", origin)
        self.send_header("Vary", "Origin")
        self.end_headers()
        self.wfile.write(body)


def main():
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"http://127.0.0.1:{PORT}/api/preferred", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
