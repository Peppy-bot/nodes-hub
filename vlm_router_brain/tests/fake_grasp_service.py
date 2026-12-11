"""A stub of the GraspGenX grasp service on 127.0.0.1, on a port the
system gives, that answers `GET /health` alone, with the grippers it is
given. It keeps the path of each request."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakeGraspService:
    def __init__(self, grippers=("openarm_v2",)) -> None:
        self.grippers = list(grippers)
        self.paths: list[str] = []
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                stub.paths.append(self.path)
                if self.path != "/health":
                    self.send_error(404)
                    return
                body = json.dumps({
                    "status": "ready", "model": "graspgenx", "planner": "diffusion", "grippers": stub.grippers,
                    "limits": {"min_points": 100, "max_points": 20000, "max_top_k": 200, "max_queue": 4},
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
