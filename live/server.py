"""Serve the public demonstration and serialize requests to one local CPU llama.cpp slot."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT if (ROOT / "examples").exists() else ROOT.parent
sys.path.insert(0, str(PROJECT / "examples"))
from ask_controller import machine, post

BASE = "http://127.0.0.1:8168"
CHECKPOINT = "DevParker/Forth-in-Weights-Qwen3-4B-GGUF"
FILE = "forth-self-invoking-4b-f16.gguf"
REV = "02d9294f0bede41c436b4576fb8a2df7ca6baf65"
slot = threading.Lock()
status = "Loading the 4B checkpoint"


def run_model():
    global status
    try:
        path = os.environ.get("FIW_MODEL") or hf_hub_download(CHECKPOINT, FILE, revision=REV)
        binary = os.environ.get("LLAMA_SERVER", "/opt/llama/llama-server")
        with subprocess.Popen([binary, "-m", path, "-ngl", "0", "-c", "512", "-np", "1", "-t", "2",
                               "-tb", "2", "--port", "8168", "--no-warmup"]) as proc:
            from urllib.request import urlopen
            while proc.poll() is None:
                try:
                    with urlopen(BASE + "/health", timeout=2) as r:
                        if r.status == 200:
                            status = "Ready"
                            break
                except OSError:
                    time.sleep(1)
            proc.wait()
        status = "Model server stopped"
    except Exception as exc:
        print(f"Model initialization failed: {type(exc).__name__}: {exc}", flush=True)
        status = "Model unavailable"


class Handler(BaseHTTPRequestHandler):
    def send(self, code, body, content="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", content)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.split("?")[0] == "/":
            self.send(200, (ROOT / "app.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/status":
            self.send(200, {"status": status})
        else:
            self.send(404, {"error": "Unknown path"})

    def do_POST(self):
        if self.path != "/api/generate":
            return self.send(404, {"error": "Unknown path"})
        if status != "Ready":
            return self.send(503, {"error": status})
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 4096:
                raise ValueError("The request must fit within 4 KB.")
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError("Expected a JSON object.")
            question, word, event = (data.get(k) for k in ("question", "word", "event"))
            if not isinstance(question, str) or not question.strip() or len(question) > 500:
                raise ValueError("Enter a question of 1–500 characters.")
            if not isinstance(word, str) or len(word)>160 or event not in ("edited", "checked"):
                raise ValueError("Choose an event and a short Forth word.")
            program = machine.assemble(word)
        except (ValueError, TypeError) as exc:
            return self.send(400, {"error": str(exc)})
        if not slot.acquire(blocking=False):
            return self.send(429, {"error": "The CPU is generating another reply. Try again shortly."})
        try:
            bit = int(event == "edited")
            header = machine.header(program, [1-bit,bit])
            prompt = (f"<|im_start|>system\n{header}\nYou are a helpful assistant.<|im_end|>\n"
                      f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
            ids = post(BASE, "/tokenize", {"content":prompt, "parse_special":True, "add_special":False})["tokens"]
            if len(ids) > 470:
                return self.send(400, {"error":"The question exceeds the demo’s 512-token context."})
            reply = post(BASE, "/completion", {"prompt":ids,"temperature":0,"n_predict":32,"seed":1,
                                                "return_tokens":True,"cache_prompt":False})
            raw = post(BASE, "/detokenize", {"tokens":reply["tokens"]})["content"]
            self.send(200, {"raw": raw, "tokens": len(reply["tokens"]), "stop": reply.get("stop_type")})
        except OSError:
            self.send(503, {"error":"The inference server is unavailable. Please retry."})
        finally:
            slot.release()


if __name__ == "__main__":
    threading.Thread(target=run_model, daemon=True).start()
    ThreadingHTTPServer(("0.0.0.0", int(os.environ.get("PORT", "7860"))), Handler).serve_forever()
