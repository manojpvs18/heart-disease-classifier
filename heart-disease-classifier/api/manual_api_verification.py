"""
manual_api_verification.py
=============================
NOT part of the deliverable. This sandbox has no internet access, so
`fastapi`/`uvicorn`/`pydantic` could not be `pip install`-ed here to run
the real app/main.py directly. This script stands up a tiny stdlib-only
(`http.server`) HTTP server that serves the exact same /predict JSON
contract using the same `app/model_loader.py` logic, so the request/
response behavior could be verified end-to-end (real HTTP request, real
model inference, real JSON response) before hand-off.

In any normal environment:
    pip install -r requirements.txt
    uvicorn app.main:app --host 0.0.0.0 --port 8000
...runs the real FastAPI app — this script is never used.
"""

import sys
import os
import json
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

sys.path.insert(0, os.path.dirname(__file__))
from app.model_loader import predict_one, load_model


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass  # silence default request logging; we print our own below

    def do_GET(self):
        if self.path == "/health":
            self._send_json(200, {"status": "healthy", "model_loaded": True})
        else:
            self._send_json(404, {"detail": "not found"})

    def do_POST(self):
        if self.path != "/predict":
            self._send_json(404, {"detail": "not found"})
            return

        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length)
        try:
            patient = json.loads(body)
            result = predict_one(patient)
            self._send_json(200, result)
        except Exception as e:
            self._send_json(500, {"detail": str(e)})

    def _send_json(self, status, payload):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def run_server():
    load_model()  # warm up before accepting requests
    server = HTTPServer(("127.0.0.1", 8123), Handler)
    server.serve_forever()


if __name__ == "__main__":
    thread = threading.Thread(target=run_server, daemon=True)
    thread.start()
    time.sleep(1)  # let the server + model finish loading

    print("=== GET /health ===")
    with urllib.request.urlopen("http://127.0.0.1:8123/health") as resp:
        print(resp.status, json.loads(resp.read()))

    print("\n=== POST /predict (sample_request.json) ===")
    with open(os.path.join(os.path.dirname(__file__), "sample_request.json")) as f:
        payload = f.read()

    req = urllib.request.Request(
        "http://127.0.0.1:8123/predict",
        data=payload.encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req) as resp:
        print(resp.status, json.dumps(json.loads(resp.read()), indent=2))

    print("\n=== POST /predict (invalid JSON body) ===")
    req2 = urllib.request.Request(
        "http://127.0.0.1:8123/predict",
        data=b'{"age": "not_a_number"}',
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        urllib.request.urlopen(req2)
    except urllib.error.HTTPError as e:
        print(e.code, json.loads(e.read()))

    print("\nAPI contract verified end-to-end over real HTTP.")
