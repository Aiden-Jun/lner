"""Training progress dashboard, served on the local network.

    .venv/bin/python scripts/dashboard.py              # watches the python run
    .venv/bin/python scripts/dashboard.py --name cpp --port 8766

Read-only: it parses data/v2/<name>/train.log and shows a few sample completions from the
best checkpoint (run on the CPU, only when the checkpoint changes, so training is not slowed).
"""

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

SAMPLE_PROMPTS = [
    "import numpy as ",
    "def read_json(path):\n    with open(path) as f:\n        return ",
    "for i, line in enumerate(",
    "class User:\n    def __init__(self, name, email):\n        self.name = name\n        self.",
    "if __name__ == ",
    "    except ValueError as e:\n        ",
]

STEP_RE = re.compile(r"^step (\d+)/(\d+) \| loss ([\d.]+) \| lr ([\d.e+-]+) \| gnorm ([\d.]+) \| ([\d,]+) tok/s \| eta ([\d.]+) min")
VAL_RE = re.compile(r"^step (\d+) \| val loss ([\d.]+)")
FINAL_RE = re.compile(r"^final \| val loss ([\d.]+)")


def parse_log(path):
    train, val = {}, {}
    info = {"max_steps": None, "params": None, "device": None, "train_tokens": None, "finished": False,
            "tok_s": None, "eta_min": None, "lr": None, "runs": 0, "tokens_per_step": None}
    if not path.exists():
        return info, [], [], []
    lines = path.read_text(errors="replace").splitlines()
    for line in lines:
        if m := STEP_RE.match(line):
            s = int(m[1])
            train[s] = float(m[3])
            info.update(max_steps=int(m[2]), lr=float(m[4]), tok_s=int(m[6].replace(",", "")), eta_min=float(m[7]))
        elif m := VAL_RE.match(line):
            val[int(m[1])] = float(m[2])
        elif m := FINAL_RE.match(line):
            if info["max_steps"]:
                val[info["max_steps"]] = float(m[1])
            info["finished"] = True
        elif line.startswith("Device "):
            info["runs"] += 1
            info["finished"] = False
            if m := re.search(r"Device (\S+) \| amp (\S+) \| ([\d.]+)M params", line):
                info.update(device=m[1], params=float(m[3]))
        elif line.startswith("Train ") and (m := re.search(r"Train ([\d.]+)M tokens", line)):
            info["train_tokens"] = float(m[1])
            if m2 := re.search(r"\| (\d+) steps", line):
                info["max_steps"] = int(m2[1])
            if m3 := re.search(r"\| (\d+) tokens/step", line):
                info["tokens_per_step"] = int(m3[1])
    tail = [l for l in lines if "Warning" not in l][-14:]
    return info, sorted(train.items()), sorted(val.items()), tail


def training_running(name):
    try:
        out = subprocess.run(["pgrep", "-f", f"v2.train --name {name}"], capture_output=True, text=True)
        return bool(out.stdout.strip())
    except OSError:
        return None


class Samples:
    """Completions from the best checkpoint, refreshed in the background when it changes."""

    def __init__(self, model_path):
        self.model_path = model_path
        self.mtime = None
        self.data = {"step": None, "val_loss": None, "items": [], "updated": None, "error": None}
        self.lock = threading.Lock()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        import torch
        torch.set_num_threads(2)
        while True:
            try:
                mtime = self.model_path.stat().st_mtime if self.model_path.exists() else None
                if mtime and mtime != self.mtime:
                    time.sleep(3)  # let the save finish
                    self._refresh()
                    self.mtime = mtime
            except Exception as e:  # keep the dashboard up whatever happens
                with self.lock:
                    self.data["error"] = f"{type(e).__name__}: {e}"
            time.sleep(15)

    def _refresh(self):
        from v2.complete import Completer
        c = Completer(self.model_path, device="cpu")
        ckpt_info = __import__("torch").load(self.model_path, map_location="cpu", weights_only=False)
        items = []
        for p in SAMPLE_PROMPTS:
            t0 = time.perf_counter()
            out = c.complete(p, max_new_tokens=32)
            items.append({"prompt": p, "completion": out, "ms": round((time.perf_counter() - t0) * 1000)})
        with self.lock:
            self.data = {"step": ckpt_info.get("step"), "val_loss": ckpt_info.get("val_loss"), "items": items,
                         "updated": time.time(), "error": None}

    def get(self):
        with self.lock:
            return dict(self.data)


def lan_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))  # no packet is sent; just picks the outgoing interface
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def make_handler(name, samples):
    log_path = REPO / f"data/v2/{name}/train.log"
    meta_path = REPO / f"data/v2/{name}/meta.json"
    page_path = Path(__file__).with_name("dashboard.html")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, body, ctype):
            data = body.encode()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                return self._send(page_path.read_text().replace("{{NAME}}", name), "text/html; charset=utf-8")
            if self.path == "/api/status":
                info, train, val, tail = parse_log(log_path)
                meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
                return self._send(json.dumps({
                    "name": name, "info": info, "train": train, "val": val, "tail": tail,
                    "running": training_running(name), "samples": samples.get(),
                    "data": {k: meta.get(k) for k in ("train_tokens", "val_tokens", "chars", "docs")},
                    "log_mtime": log_path.stat().st_mtime if log_path.exists() else None, "now": time.time(),
                }), "application/json")
            self.send_error(404)

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="python")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="0.0.0.0", help="0.0.0.0 = reachable from the local network")
    args = ap.parse_args()
    samples = Samples(REPO / f"models/v2/{args.name}.pt")
    server = ThreadingHTTPServer((args.host, args.port), make_handler(args.name, samples))
    print(f"Dashboard for '{args.name}':  http://localhost:{args.port}   |   on your network: http://{lan_ip()}:{args.port}")
    print("Ctrl-C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    os.environ.setdefault("PYTHONWARNINGS", "ignore")
    main()
