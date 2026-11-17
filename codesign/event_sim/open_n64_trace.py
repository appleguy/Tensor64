"""Serve one trace file on 127.0.0.1:9001 (CORS for ui.perfetto.dev) and open it in Chrome. Run on the viewing machine:
python3 open_n64_trace.py FILE [--timeout 900] [--no-open]
Prints the exact ui.perfetto.dev URL, serves until the first completed GET of the file (Perfetto buffers the whole trace
in the browser) or the timeout (default 15 min; Chrome's local-network prompt can take minutes to approve), then exits 0.
Exit 1 on timeout with no fetch, 2 on a missing file or a busy port. HEAD/OPTIONS preflights do not count as a fetch."""
import argparse
import http.server
import subprocess
import sys
import threading
from pathlib import Path


def make_server(f, port, fetched):
    class H(http.server.BaseHTTPRequestHandler):
        def _h(self, body=True):
            if self.path.split("?")[0].lstrip("/") != f.name:
                return self.send_error(404)
            self.send_response(200)
            for k, v in (("Access-Control-Allow-Origin", "*"), ("Access-Control-Allow-Private-Network", "true"),
                         ("Content-Type", "application/octet-stream"), ("Content-Length", str(f.stat().st_size))):
                self.send_header(k, v)
            self.end_headers()
            if body:
                self.wfile.write(f.read_bytes())
                self.wfile.flush()
                fetched.set()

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

    return http.server.HTTPServer(("127.0.0.1", port), H)


def url_for(f, port):
    return f"https://ui.perfetto.dev/#!/?url=http://127.0.0.1:{port}/{f.name}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--port", type=int, default=9001)
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--no-open", action="store_true", help="print the URL instead of opening Chrome")
    a = ap.parse_args(argv)
    f = Path(a.file).resolve()
    if not f.is_file():
        print(f"no such file: {f}", file=sys.stderr)
        return 2
    fetched = threading.Event()
    try:
        s = make_server(f, a.port, fetched)
    except OSError as e:
        print(f"cannot bind 127.0.0.1:{a.port}: {e}", file=sys.stderr)
        return 2
    threading.Thread(target=s.serve_forever, daemon=True).start()
    url = url_for(f, a.port)
    print(url, flush=True)
    if not a.no_open:
        subprocess.run(["open", "-a", "Google Chrome", url], check=False)
    try:
        ok = fetched.wait(a.timeout)
    except KeyboardInterrupt:
        ok = False
    s.shutdown()
    s.server_close()
    print("fetched; exiting" if ok else "no fetch before timeout; exiting", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
