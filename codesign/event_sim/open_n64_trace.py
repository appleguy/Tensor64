"""Serve one trace file on 127.0.0.1:9001 (CORS for ui.perfetto.dev) and exit after it is fetched. Run on the viewing machine:
python3 open_n64_trace.py FILE [--timeout 120]; then open https://ui.perfetto.dev/#!/?url=http://127.0.0.1:9001/<FILE name>."""
import argparse
import http.server
import threading
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("file")
ap.add_argument("--port", type=int, default=9001)
ap.add_argument("--timeout", type=float, default=120)
a = ap.parse_args()
f = Path(a.file).resolve()
done = threading.Event()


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
            done.set()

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
done.wait(a.timeout)
s.shutdown()
