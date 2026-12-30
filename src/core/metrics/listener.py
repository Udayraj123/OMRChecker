# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Serves ``/metrics`` for a folder run started from the CLI (native hosts only)."""

from __future__ import annotations

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from typing import TYPE_CHECKING, override

from src.core.metrics.registry import CONTENT_TYPE

if TYPE_CHECKING:
    from collections.abc import Iterator

    from src.core.metrics.registry import RunMetrics

LOOPBACK_HOST = "127.0.0.1"


def _handler_for(registry: RunMetrics) -> type[BaseHTTPRequestHandler]:
    class MetricsHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path.split("?", 1)[0] != "/metrics":
                self.send_error(404)
                return
            body = registry.render_prometheus().encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", CONTENT_TYPE)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        @override
        def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
            # Keep the console clean: every scrape would otherwise print an access line.
            return

    return MetricsHandler


@contextmanager
def serve_metrics(port: int, registry: RunMetrics) -> Iterator[ThreadingHTTPServer]:
    """Serve the registry on loopback for the duration of the block."""
    server = ThreadingHTTPServer((LOOPBACK_HOST, port), _handler_for(registry))
    thread = Thread(target=server.serve_forever, name="omr-metrics", daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
