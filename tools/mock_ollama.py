"""A stand-in for Ollama, for working on the dashboard without a model.

    python3 tools/mock_ollama.py            # listens on 127.0.0.1:11434
    python3 tools/mock_ollama.py 11500      # another port

It answers the endpoints the dashboard uses (/api/version, /api/tags,
/api/ps, /api/chat, /api/generate, /v1/chat/completions) with responses
shaped like Ollama 0.40's, streaming made-up tokens at a steady rate.
"""

import json
import random
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# name -> (bytes on disk, bytes loaded, tokens per second, extra detail fields)
MODELS = {
    "qwen3.8:27b": (18_174_721_847, 19_588_583_144, 24.0,
                    {"format": "safetensors", "family": "", "parameter_size": "", "quantization_level": "nvfp4", "runner": "mlx"}),
    "qwen3.6:35b-a3b": (23_400_000_000, 25_100_000_000, 46.0,
                        {"format": "gguf", "family": "qwen36moe", "parameter_size": "35.1B", "quantization_level": "Q4_K_M", "runner": "ggml"}),
    "gemma4:12b": (7_700_000_000, 9_200_000_000, 61.0,
                   {"format": "gguf", "family": "gemma4", "parameter_size": "12.2B", "quantization_level": "Q4_K_M", "runner": "ggml"}),
}
WORDS = ("the model reads a prompt and writes one token at a time while the dashboard "
         "counts them and measures how quickly they arrive on this machine").split()
loaded = {}  # name -> expiry time
lock = threading.Lock()


def now_iso():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def touch(model, keep_alive_seconds=300):
    with lock:
        first_use = model not in loaded
        loaded[model] = datetime.now().astimezone() + timedelta(seconds=keep_alive_seconds)
    return first_use


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def send_json(self, body, status=200):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def start_stream(self, content_type):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

    def chunk(self, text):
        data = text.encode()
        self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
        self.wfile.flush()

    def end_stream(self):
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    def do_GET(self):
        if self.path == "/api/version":
            return self.send_json({"version": "0.40.23"})
        if self.path == "/api/tags":
            models = [{"name": name, "model": name, "modified_at": "2026-12-13T14:41:57.390028812-05:00", "size": disk,
                       "digest": "0" * 64, "details": {"parent_model": "", "families": None, **details},
                       "capabilities": ["completion", "vision", "tools", "thinking"]}
                      for name, (disk, _, _, details) in MODELS.items()]
            models.append({"name": "nomic-embed-text:latest", "model": "nomic-embed-text:latest",
                           "modified_at": "2026-11-01T12:26:06.527808474-05:00", "size": 274302450, "digest": "1" * 64,
                           "details": {"format": "gguf", "family": "nomic-bert", "parameter_size": "137M",
                                       "quantization_level": "F16", "context_length": 2048, "runner": "ggml"},
                           "capabilities": ["embedding"]})
            models.append({"name": "glm-5.2:cloud", "model": "glm-5.2:cloud", "remote_model": "glm-5.2",
                           "remote_host": "https://ollama.com", "modified_at": "2026-08-15T19:29:33.066757142-04:00",
                           "size": 290, "digest": "2" * 64,
                           "details": {"format": "", "family": "", "parameter_size": "756B", "quantization_level": "",
                                       "context_length": 1000000},
                           "capabilities": ["thinking", "completion", "tools"]})
            return self.send_json({"models": models})
        if self.path == "/api/ps":
            with lock:
                for name in [n for n, expiry in loaded.items() if expiry < datetime.now().astimezone()]:
                    del loaded[name]
                models = [{"name": name, "model": name, "size": MODELS[name][1], "digest": "0" * 64,
                           "details": {"parent_model": "", "families": None, **MODELS[name][3]},
                           "expires_at": expiry.isoformat(), "size_vram": MODELS[name][1],
                           "context_length": 32768, "runner": MODELS[name][3].get("runner")}
                          for name, expiry in loaded.items()]
            return self.send_json({"models": models})
        self.send_json({"error": "not found"}, 404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        try:
            request = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            return self.send_json({"error": "invalid json"}, 400)
        model = request.get("model", "")
        if model not in MODELS:
            return self.send_json({"error": f"model '{model}' not found"}, 404)

        if self.path == "/api/generate" and request.get("keep_alive") == 0:
            with lock:
                loaded.pop(model, None)
            return self.send_json({"model": model, "created_at": now_iso(), "response": "", "done": True, "done_reason": "unload"})

        load_seconds = 2.5 if touch(model) else 0.002
        time.sleep(load_seconds)
        if self.path == "/api/generate" and not request.get("prompt"):
            return self.send_json({"model": model, "created_at": now_iso(), "response": "", "done": True, "done_reason": "load"})

        prompt_text = json.dumps(request.get("messages") or request.get("prompt") or "")
        prompt_tokens = max(8, len(prompt_text) // 4)
        prompt_seconds = prompt_tokens / 900.0
        options = request.get("options", {})
        count = int(options.get("num_predict") or request.get("max_tokens") or random.randint(60, 220))
        count = min(count, random.randint(int(count * 0.6) + 1, count)) if count > 40 else count
        rate = MODELS[model][2] * random.uniform(0.9, 1.08)
        stream = request.get("stream", True)
        started = time.time()
        time.sleep(prompt_seconds)

        def final_stats():
            eval_seconds = count / rate
            return {"total_duration": int((time.time() - started + load_seconds) * 1e9),
                    "load_duration": int(load_seconds * 1e9), "prompt_eval_count": prompt_tokens,
                    "prompt_eval_cached_count": 0, "prompt_eval_duration": int(prompt_seconds * 1e9),
                    "eval_count": count, "eval_duration": int(eval_seconds * 1e9)}

        try:
            if self.path in ("/api/chat", "/api/generate"):
                chat = self.path == "/api/chat"
                piece = lambda text: {"message": {"role": "assistant", "content": text}} if chat else {"response": text}
                if not stream:
                    time.sleep(count / rate)
                    text = " ".join(random.choice(WORDS) for _ in range(count))
                    return self.send_json({"model": model, "created_at": now_iso(), **piece(text), "done": True,
                                           "done_reason": "stop", **final_stats()})
                self.start_stream("application/x-ndjson")
                for _ in range(count):
                    time.sleep(1.0 / rate)
                    self.chunk(json.dumps({"model": model, "created_at": now_iso(), **piece(" " + random.choice(WORDS)), "done": False}) + "\n")
                self.chunk(json.dumps({"model": model, "created_at": now_iso(), **piece(""), "done": True,
                                       "done_reason": "stop", **final_stats()}) + "\n")
                return self.end_stream()

            if self.path == "/v1/chat/completions":
                base = {"id": "chatcmpl-mock", "object": "chat.completion.chunk", "created": int(time.time()),
                        "model": model, "system_fingerprint": "fp_ollama"}
                self.start_stream("text/event-stream")
                for _ in range(count):
                    time.sleep(1.0 / rate)
                    delta = {"choices": [{"index": 0, "delta": {"content": " " + random.choice(WORDS)}, "finish_reason": None}]}
                    self.chunk("data: " + json.dumps({**base, **delta}) + "\n\n")
                self.chunk("data: " + json.dumps({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}) + "\n\n")
                usage = {"choices": [], "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": count,
                                                  "total_tokens": prompt_tokens + count},
                         "timings": {"prompt_n": prompt_tokens, "prompt_ms": prompt_seconds * 1000, "predicted_n": count,
                                     "predicted_ms": count / rate * 1000, "predicted_per_second": rate}}
                self.chunk("data: " + json.dumps({**base, **usage}) + "\n\n")
                self.chunk("data: [DONE]\n\n")
                return self.end_stream()
        except (BrokenPipeError, ConnectionResetError):
            return  # the client went away mid-stream
        self.send_json({"error": "not found"}, 404)


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 11434
    print(f"Mock Ollama listening on http://127.0.0.1:{port}")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
