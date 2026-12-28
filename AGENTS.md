# Architecture and rules: K13 Chat for Ubuntu (llama.cpp CUDA chat, search on the K13)

## Platform
Runs **natively on Ubuntu 24.04+ with an NVIDIA GPU** (target: RTX 4060, 8 GB) as **systemd user services**. No containers, no Ollama, no PyTorch
in this repo. All logic and all installer scripts are **Python**; do not add shell scripts. Ported from `ecradtke/gamingport`.

The K13 also runs Ubuntu, with `ecradtke/ubuntu2` (installed in `/opt/fetch42`, root systemd units, bash scripts). It keeps the RSS sync, Qdrant,
the embedding model (BGE on its NPU), backups and reports; PostgreSQL and FreshRSS are on the NAS. Instructions for the K13 use that repo's commands
(`./scripts/k13ctl.sh`, services `qdrant` and `openvino`). Its port 11434 has no password: only ever tell the user to open it to this PC.

## Services
| Service | Role | Default address |
|---|---|---|
| `ai` | `ai/server.py` (FastAPI), the one AI API: chat goes to a `llama-server` child process (`ai/llama_chat.py`, `127.0.0.1:LLAMA_PORT`, default 8081); embedding endpoints are forwarded to the K13 (`EMBED_URL`); NVIDIA telemetry (`ai/nvidia.py`) | `127.0.0.1:11434` |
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
1. **Chat = llama.cpp CUDA here; embeddings and Qdrant = the K13.** Keep one API on port 11434. Do not add a local Qdrant or embedding model.
2. **The search vector must come from the model that indexed Qdrant**, which is the K13's.
3. **Never put secrets in git** (this repository is public). Credentials live only in `.env`: comments on their own line, quote values with spaces.
4. The scripts run with the system `python3` before the venvs exist: standard library only (psutil is optional in `k13svc.py`).
5. Nothing listens beyond `127.0.0.1` unless the user sets `WEB_HOST` or `AI_HOST`.
6. One persona: "Analytical Unbiased" (`SYSTEM_PROMPT` in `web/app.py`).
