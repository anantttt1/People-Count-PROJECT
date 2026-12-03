"""Test harness: serves public/ exactly like Vercel does (same headers) and stands in for the one piece
that cannot be installed in the test container: the onnxruntime-web files.

  * /vendor/ort/ort.wasm.min.js  -> a tiny stand-in that implements the few onnxruntime-web calls the app
                                   uses (InferenceSession.create / run, Tensor) and forwards the tensor to
  * POST /__infer                -> NATIVE onnxruntime (Python) running the very same .onnx file.

So the app code, worker, camera, tracker, UI and PWA are real; only the inference engine is swapped for
native onnxruntime. On Vercel the real onnxruntime-web is installed by `npm install` + `npm run build`.
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
PUBLIC = ROOT / "public"
ASSETS = Path(__file__).resolve().parent / "assets"

TYPES = {
    ".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
    ".json": "application/json", ".webmanifest": "application/manifest+json", ".svg": "image/svg+xml",
    ".png": "image/png", ".jpg": "image/jpeg", ".woff2": "font/woff2", ".onnx": "application/octet-stream",
    ".txt": "text/plain; charset=utf-8",
}
# Same headers as vercel.json
COMMON = {
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Embedder-Policy": "require-corp",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}

SHIM = r"""
// TEST-ONLY stand-in for onnxruntime-web: forwards tensors to native onnxruntime over HTTP.
(function () {
  class Tensor { constructor(type, data, dims) { this.type = type; this.data = data; this.dims = dims; } }
  const env = { wasm: {}, logLevel: 'error', versions: { web: 'test-bridge (native onnxruntime)' } };
  class Session {
    constructor(len) { this.len = len; this.inputNames = ['images']; this.outputNames = ['output0']; }
    async run(feeds) {
      const t = feeds[this.inputNames[0]];
      const res = await fetch('/__infer?model=' + this.len, { method: 'POST', body: new Uint8Array(t.data.buffer, t.data.byteOffset, t.data.byteLength) });
      if (!res.ok) throw new Error('bridge ' + res.status + ': ' + (await res.text()));
      const dims = JSON.parse(res.headers.get('X-Dims'));
      return { output0: new Tensor('float32', new Float32Array(await res.arrayBuffer()), dims) };
    }
  }
  self.ort = { env, Tensor, InferenceSession: { create: async (bytes) => new Session(bytes.byteLength) } };
})();
"""


class Bridge:
    def __init__(self):
        self.sessions: dict[int, tuple[ort.InferenceSession, threading.Lock]] = {}
        for f in (PUBLIC / "models").glob("*.onnx"):
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            self.sessions[f.stat().st_size] = (ort.InferenceSession(str(f), opts, providers=["CPUExecutionProvider"]), threading.Lock())
        self.calls = 0

    def run(self, model_len: int, body: bytes):
        sess, lock = self.sessions[model_len]
        x = np.frombuffer(body, dtype=np.float32).reshape(1, 3, 640, 640)
        with lock:
            out = sess.run(None, {sess.get_inputs()[0].name: x})[0]
        self.calls += 1
        return np.ascontiguousarray(out, dtype=np.float32)


def make_handler(bridge: Bridge):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):  # quiet
            pass

        def _send(self, status, body: bytes, ctype="text/plain", extra=None):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            for k, v in {**COMMON, **(extra or {})}.items():
                self.send_header(k, v)
            try:
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass   # the browser closed the page mid-request: nothing to do

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/vendor/ort/manifest.json":
                return self._send(200, json.dumps({"version": "test-bridge", "bundle": "ort.wasm.min.js"}).encode(), "application/json")
            if path == "/vendor/ort/ort.wasm.min.js":
                return self._send(200, SHIM.encode(), TYPES[".js"], {"Cache-Control": "no-cache"})
            if path.startswith("/__assets/"):
                f = (ASSETS / Path(path).name)
                return self._send(200, f.read_bytes(), TYPES.get(f.suffix, "application/octet-stream")) if f.is_file() else self._send(404, b"nf")
            rel = "index.html" if path == "/" else path.lstrip("/")
            f = (PUBLIC / rel).resolve()
            if PUBLIC.resolve() not in f.parents and f != PUBLIC.resolve():
                return self._send(403, b"forbidden")
            if not f.is_file():
                return self._send(404, b"not found")
            extra = {"Cache-Control": "no-cache"}
            if f.name == "sw.js":
                extra["Service-Worker-Allowed"] = "/"
            self._send(200, f.read_bytes(), TYPES.get(f.suffix, "application/octet-stream"), extra)

        do_HEAD = do_GET

        def do_POST(self):
            u = urlparse(self.path)
            if u.path != "/__infer":
                return self._send(404, b"nf")
            n = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(n)
            try:
                out = bridge.run(int(parse_qs(u.query)["model"][0]), body)
            except Exception as exc:  # noqa: BLE001
                return self._send(500, str(exc).encode())
            self._send(200, out.tobytes(), "application/octet-stream", {"X-Dims": json.dumps(list(out.shape))})

    return Handler


def start(port: int = 0):
    bridge = Bridge()
    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(bridge))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, bridge
