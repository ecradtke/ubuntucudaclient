# Platform Rule: K13 Chat for Ubuntu (native, no containers)

- Ubuntu 24.04+ with an NVIDIA GPU (RTX 4060, 8 GB). Two systemd user services written by `scripts/k13svc.py`: `k13-chat-ai`, `k13-chat-web`.
- Chat: llama.cpp `llama-server` (official Ubuntu CUDA build, GGUF), started by `ai/server.py` (port 11434).
- Search: the K13 over the LAN, on Ubuntu with `ecradtke/ubuntu2` (Qdrant `:6333`, embeddings `:11434`).
- Scripts are Python: `scripts/install.py`, `scripts/k13ctl.py`, `scripts/install_llama.py`, `scripts/update.py`. See `AGENTS.md`.
