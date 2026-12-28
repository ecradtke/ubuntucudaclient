# Architecture and rules: K13 Chat for Ubuntu (llama.cpp CUDA chat, search in the K13's Qdrant)

## Platform
Runs **natively on Ubuntu 24.04+ with an NVIDIA GPU** (target: RTX 4060, 8 GB) as **systemd user services**. No containers, no Ollama, no PyTorch
in this repo. All logic and all installer scripts are **Python**; do not add shell scripts. Ported from `ecradtke/gamingport`.

The K13 also runs Ubuntu, with `ecradtke/ubuntu2` (in `/opt/fetch42`; `./scripts/k13ctl.sh`). This PC uses it **only as a database**: the portal reads
its Qdrant on port 6333. Do not call the K13's AI server (port 11434): it has no password and stays on the K13's 127.0.0.1.

## Services
| Service | Role | Default address |
|---|---|---|
| `ai` | `ai/server.py` (FastAPI), the one AI API: chat goes to a `llama-server` child process (`ai/llama_chat.py`, `127.0.0.1:LLAMA_PORT`, default 8081); questions are embedded by a second `llama-server` on the CPU (`ai/embedder.py`, `127.0.0.1:EMBED_PORT`, default 8083); NVIDIA telemetry (`ai/nvidia.py`) | `127.0.0.1:11434` |
| `web` | Streamlit portal `web/app.py` | `127.0.0.1:8501` |

`scripts/k13svc.py` writes the units (`k13-chat-<svc>.service`). A unit runs `k13ctl.py _run <svc>`, which reads `.env`, builds the command and
environment (`build()`) and execs the program. systemd restarts failures and stops the whole process group. Output goes to `logs/<svc>.log`.
Exit code 78 means a configuration error and is not retried.

## GPU
- llama.cpp's official Ubuntu CUDA build (`scripts/install_llama.py`, `K13_HOME/llama.cpp`). Model ids are `<hf-repo>:<quant>`; GGUFs go to
  `LLAMA_MODELS_DIR`.
- Context per model: `CHAT_MODELS` in `ai/llama_chat.py` (q8_0 KV cache). It must match `context` in `web/k13_models.py`. Sizes are chosen for 8 GB.
- Out of VRAM while loading: `load_chat_model()` retries with `smaller_contexts()`. A switch that ends up partly on the CPU is rolled back unless
  `SWITCH_ALLOW_CPU=on`.

## Rules
1. **Chat on the GPU and question embeddings on the CPU, both here; Qdrant on the K13.** Keep one API on port 11434. Do not add a local Qdrant.
2. **Embed questions exactly like ubuntu2 embeds articles** (`_compute_embedding` in its `openvino/server.py`): `BAAI/bge-base-en-v1.5`, no prefix,
   512 tokens, **mean** pooling (not BGE's default CLS), normalized. `k13ctl.py k13` checks this against the stored vectors.
3. **Never put secrets in git** (this repository is public). Credentials live only in `.env`: comments on their own line, quote values with spaces.
4. The scripts run with the system `python3` before the venvs exist: standard library only (psutil is optional in `k13svc.py`).
5. Nothing listens beyond `127.0.0.1` unless the user sets `WEB_HOST` or `AI_HOST`.
6. One persona: "Analytical Unbiased" (`SYSTEM_PROMPT` in `web/app.py`).
