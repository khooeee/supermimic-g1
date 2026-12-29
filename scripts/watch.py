"""Watch a trained robot live, in the real simulator: uv run python scripts/watch.py

Opens a page on this computer only. Press Control-C here to stop.
"""

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from supermimic_g1.live_show import LiveShow
from supermimic_g1.robot_view import RobotView

PAGE = Path(__file__).parent.parent / "demo" / "live.html"


def make_handler(show: LiveShow):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/":
                self._start("text/html; charset=utf-8")
                self.wfile.write(PAGE.read_bytes())
            elif self.path == "/status":
                self._start("application/json")
                self.wfile.write(json.dumps(show.status()).encode())
            elif self.path.startswith("/pictures"):
                self._start("multipart/x-mixed-replace; boundary=next")
                try:
                    while True:
                        self.wfile.write(b"--next\r\nContent-Type: image/jpeg\r\n\r\n")
                        self.wfile.write(show.next_picture() + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass  # the page was closed
            else:
                self.send_error(404)

        def do_POST(self) -> None:
            show.control(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(204)
            self.end_headers()

        def _start(self, kind: str) -> None:
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()

        def log_message(self, *_) -> None:
            pass

    return Handler


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--controller", default="runs/supermimic-0.pt")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    show = LiveShow(RobotView(args.controller))
    threading.Thread(target=show.run, daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(show))
    server.daemon_threads = True
    print(f"Open http://127.0.0.1:{args.port}", flush=True)
    server.serve_forever()
