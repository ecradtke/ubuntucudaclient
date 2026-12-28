"""Question embeddings on this PC's CPU: a small llama-server that runs next to the chat one.

Search only works when a question is embedded exactly like the stored articles. The K13 (ecradtke/ubuntu2,
openvino/server.py) indexes them with BAAI/bge-base-en-v1.5: no prefix, at most 512 tokens, the MEAN of all token
vectors, scaled to length 1. BGE's own default is the first token's vector (CLS) instead, so --pooling mean below is
essential. `scripts/k13ctl.py k13` compares this embedder with the vectors stored in Qdrant.

It uses no VRAM: the model is ~220 MB and a question takes a fraction of a second on the CPU.
"""
from __future__ import annotations

import atexit
import collections
import logging
import os
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional

import requests

import llama_chat

logger = logging.getLogger("ai-server.embed")

# The GGUF conversion of BAAI/bge-base-en-v1.5, unquantized (16-bit)
DEFAULT_EMBED_MODEL = "CompendiumLabs/bge-base-en-v1.5-gguf:F16"
EMBED_MODEL = (os.getenv("EMBED_MODEL") or "").strip() or DEFAULT_EMBED_MODEL
EMBED_PORT = int(os.getenv("EMBED_PORT") or "8083")
BASE_URL = f"http://127.0.0.1:{EMBED_PORT}"
MAX_TOKENS = 512   # the K13 cuts longer texts here too
RETRY_SECONDS = 60


class Embedder:
    def __init__(self):
        self.proc: Optional[subprocess.Popen] = None
        self.state = "loading"          # loading, ready or error
        self.error: Optional[str] = None
        self.tail = collections.deque(maxlen=20)
        self._closing = threading.Event()
        atexit.register(self.stop)

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def ready(self) -> bool:
        return self.state == "ready" and self.alive()

    def status(self) -> Dict[str, Any]:
        return {"ok": self.ready(), "model": EMBED_MODEL, "hardware": "CPU (this PC)",
                "error": None if self.ready() else (self.error or "the embedding model is still loading")}

    def run_forever(self) -> None:
        """Thread body: download and start the model, then start it again whenever it stops."""
        while not self._closing.is_set():
            if self.state == "ready" and not self.alive():
                self.error = f"the embedding server stopped (exit code {llama_chat.explain_exit(self.proc.returncode)})"
                logger.error(f"[embed] {self.error}. Restarting it...")
                self.state = "loading"
            if self.state != "ready":
                try:
                    self._start()
                    self.state, self.error = "ready", None
                    logger.info(f"[embed] Ready: {EMBED_MODEL} on this PC's CPU")
                except Exception as e:  # no network, no llama-server yet, ...: keep trying
                    self._kill()
                    self.state, self.error = "error", str(e)
                    logger.error(f"[embed] {e}. Next try in {RETRY_SECONDS} s")
                    self._closing.wait(RETRY_SECONDS)
            self._closing.wait(3)

    def _start(self) -> None:
        path = llama_chat.ensure_gguf(EMBED_MODEL)
        if not os.access(llama_chat.LLAMA_SERVER_BIN, os.X_OK):
            raise RuntimeError(f"llama-server not found at {llama_chat.LLAMA_SERVER_BIN}. Run python3 scripts/install_llama.py")
        llama_chat.stop_strays(EMBED_PORT)
        n = str(MAX_TOKENS)
        cmd = [llama_chat.LLAMA_SERVER_BIN, "--model", path, "--host", "127.0.0.1", "--port", str(EMBED_PORT),
               "--embeddings", "--pooling", "mean", "--ctx-size", n, "--batch-size", n, "--ubatch-size", n, "--parallel", "1",
               "--device", "none", "--n-gpu-layers", "0", "--no-webui"]
        logger.info("[embed] Starting: " + " ".join(cmd))
        self.tail.clear()
        # An empty CUDA_VISIBLE_DEVICES keeps even the CUDA runtime from reserving VRAM
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                                     env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
        threading.Thread(target=self._pump, args=(self.proc,), daemon=True).start()
        deadline = time.time() + 120
        while time.time() < deadline and not self._closing.is_set():
            if self.proc.poll() is not None:
                time.sleep(0.3)
                raise RuntimeError(f"the embedding server exited (code {llama_chat.explain_exit(self.proc.returncode)}): "
                                   + (self.tail[-1] if self.tail else "no output"))
            try:
                if requests.get(f"{BASE_URL}/health", timeout=2).status_code == 200:
                    return
            except requests.RequestException:
                pass
            time.sleep(0.5)
        raise RuntimeError("the embedding server did not start within 2 minutes")

    def _pump(self, proc: subprocess.Popen) -> None:
        for line in proc.stdout:   # must be read, or the pipe fills up; kept only to explain a failure
            if line.strip():
                self.tail.append(line.strip()[:300])

    def _kill(self) -> None:
        p, self.proc = self.proc, None
        if p is not None and p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()

    def stop(self) -> None:
        self._closing.set()
        self._kill()

    def embed(self, texts: List[str]) -> List[List[float]]:
        """One vector of length 1 per text. Blocking."""
        prompts = []
        for text in texts:
            r = requests.post(f"{BASE_URL}/tokenize", json={"content": text, "add_special": True}, timeout=30)
            r.raise_for_status()
            tokens = r.json()["tokens"]
            if len(tokens) > MAX_TOKENS:   # keep the closing [SEP], like the K13's tokenizer
                tokens = tokens[:MAX_TOKENS - 1] + tokens[-1:]
            prompts.append(tokens)
        r = requests.post(f"{BASE_URL}/v1/embeddings", json={"input": prompts}, timeout=120)
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
        return [d["embedding"] for d in sorted(r.json()["data"], key=lambda d: d["index"])]
