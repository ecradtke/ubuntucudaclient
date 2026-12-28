"""Download the chat and embedding models named in the environment, if they are not on disk yet (used by the installer)."""
import os
import sys

import embedder
import llama_chat

if __name__ == "__main__":
    good = True
    for model in (os.getenv("CHAT_MODEL") or llama_chat.DEFAULT_CHAT_MODEL, embedder.EMBED_MODEL):
        try:
            print(f"[+] {llama_chat.ensure_gguf(model)}", flush=True)
        except Exception as e:
            good = False
            print(f"[!] {model}: {e}", flush=True)
    sys.exit(0 if good else 1)
