"""Serve one trace file on 127.0.0.1:9001 (CORS for ui.perfetto.dev) and open it in Chrome. Run on the viewing machine:
python3 open_n64_trace.py FILE [--timeout 900] [--no-open]
It keeps serving repeated fetches until the timeout: Chrome's local-network permission prompt can take minutes to
approve, and the UI may refetch after approval, so the server must not exit on the first fetch."""
import argparse
import http.server
import subprocess
import threading
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("file")
ap.add_argument("--port", type=int, default=9001)
ap.add_argument("--timeout", type=float, default=900)
ap.add_argument("--no-open", action="store_true", help="print the URL instead of opening Chrome")
a = ap.parse_args()
f = Path(a.file).resolve()


class H(http.server.BaseHTTPRequestHandler):
    def _h(self, body=True):
        if self.path.lstrip("/") != f.name:
            return self.send_error(404)
        self.send_response(200)
        for k, v in (("Access-Control-Allow-Origin", "*"), ("Access-Control-Allow-Private-Network", "true"),
                     ("Content-Type", "application/octet-stream"),
                     ("Content-Length", str(f.stat().st_size))):
            self.send_header(k, v)
        self.end_headers()
        if body:
            self.wfile.write(f.read_bytes())

    do_GET = _h

    def do_HEAD(self):
        self._h(False)

    def do_OPTIONS(self):
        self.send_response(204)
        for k in ("Access-Control-Allow-Origin", "Access-Control-Allow-Headers", "Access-Control-Allow-Methods"):
            self.send_header(k, "*")
        # Chrome Private Network Access: an https page fetching loopback sends this preflight.
        self.send_header("Access-Control-Allow-Private-Network", "true")
        self.end_headers()

    def log_message(self, fmt, *x):
        print(fmt % x, flush=True)


s = http.server.HTTPServer(("127.0.0.1", a.port), H)
threading.Thread(target=s.serve_forever, daemon=True).start()
url = f"https://ui.perfetto.dev/#!/?url=http://127.0.0.1:{a.port}/{f.name}"
print(url, flush=True)
if not a.no_open:
    subprocess.run(["open", "-a", "Google Chrome", url], check=False)
time.sleep(a.timeout)
s.shutdown()
