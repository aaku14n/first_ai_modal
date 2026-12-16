"""Shared HTTP /stream transport for the original synthesizer and E5."""
import base64
import json
import time
from http.server import BaseHTTPRequestHandler

import numpy as np


def stream_handler(synthesize, token=None):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/stream":
                self.send_error(404)
                return
            if token and self.headers.get("Authorization") != "Bearer " + token:
                self.send_error(401)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 8192:
                    raise ValueError("Request size")
                request = json.loads(self.rfile.read(size))
                audio_stream = synthesize(request)
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self.end_headers()
                began = time.perf_counter()
                count = 0
                for count, audio in enumerate(audio_stream, 1):
                    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
                    self.wfile.write(
                        (
                            json.dumps(
                                {
                                    "type": "audio",
                                    "sequence": count,
                                    "sample_rate": 24000,
                                    "pcm16": base64.b64encode(pcm).decode(),
                                    "server_elapsed": time.perf_counter() - began,
                                }
                            )
                            + "\n"
                        ).encode()
                    )
                    self.wfile.flush()
                self.wfile.write(
                    (
                        json.dumps(
                            {"type": "done", "frames": count, "server_elapsed": time.perf_counter() - began}
                        )
                        + "\n"
                    ).encode()
                )
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception:
                self.close_connection = True
            finally:
                self.close_connection = True

        def log_message(self, *_):
            pass

    return Handler
