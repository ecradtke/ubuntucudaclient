# K13 Chat for Ubuntu (llama.cpp CUDA chat on an NVIDIA GPU, search on the K13)

The Ubuntu port of [gamingport](https://github.com/ecradtke/gamingport), tuned for an **RTX 4060 with 8 GB**. It runs natively as two
systemd user services (no Docker, no root), and every script is Python.

This PC only **chats**. The **K13** keeps doing everything else: the FreshRSS → PostgreSQL → Qdrant sync, the embedding model, Qdrant itself,
backups and reports. The portal here searches the K13's Qdrant and asks the K13 to embed each question, so the search vectors always
match the stored ones.

```
 Ubuntu PC (NVIDIA)                                         K13 (LAN)
 browser ─► web (Streamlit :8501) ─┬─► ai (AI server :11434) ─┬─ llama-server (CUDA, :8081): chat on the GPU
                                   │                          └─ /api/embed ──────────────► K13 AI server :11434 (BGE on the NPU)
                                   └─────────────────────────────────────────────────────► K13 Qdrant :6333 (rss_articles)
```

## Quick start (Ubuntu 24.04 or newer)

```bash
sudo ubuntu-drivers install                 # NVIDIA driver; reboot afterwards, then nvidia-smi should list the card
sudo apt install git python3-venv
git clone https://github.com/ecradtke/ubuntucudaclient.git ~/k13chat
cd ~/k13chat
python3 scripts/install.py                  # the first run creates .env and stops
nano .env                                   # set K13_HOST to the K13's LAN address
python3 scripts/install.py                  # installs everything and starts it
scripts/k13ctl.py logs ai                   # the first start downloads the chat model (~5 GB); Ctrl+C stops watching
scripts/k13ctl.py test
```

Then open <http://localhost:8501>. The full guide (K13 side, VRAM, troubleshooting) is [docs/install_ubuntu.md](docs/install_ubuntu.md).

## Services

| Service | What it is | Address |
|---|---|---|
| `ai` (`k13-chat-ai.service`) | `ai/server.py`: Ollama-style API. Starts and supervises llama.cpp's `llama-server` (official Ubuntu CUDA build), forwards embedding calls to the K13, reports VRAM / load / temperature from `nvidia-smi` | `127.0.0.1:11434` |
| `web` (`k13-chat-web.service`) | Streamlit portal: **Intelligence RAG**, **Model Switcher**, **k13ctl Services**, **Config (.env)** | `127.0.0.1:8501` |

## Scripts (`scripts/`)

| Script | Purpose |
|---|---|
| `install.py` | Installer, safe to run again. `--lan` opens the portal to your network, `--boot` starts it before you log in, `--launcher` adds a menu entry, `--cuda 13` picks the CUDA 13 build |
| `install_llama.py` | Install or upgrade llama.cpp's Ubuntu CUDA build and its CUDA runtime libraries |
| `k13ctl.py` | `status`, `start/stop/restart <ai\|web\|all>`, `logs <svc>`, `test`, `k13`, `gpu`, `mem`, `probe` |
| `diagnose_gpu.py` | Read-only report on why the model is not on the GPU, and whether the K13 is reachable |
| `update.py` | `git pull`, refresh the Python packages and units, restart |
| `desktop_launcher.py` | Add "K13 Chat" to the applications menu |
| `uninstall.py` | Stop and remove the services (data kept) |
| `k13svc.py` | The service layer the others share: `.env`, paths, systemd units |

## What differs from gamingport

| | gamingport (Windows) | here (Ubuntu) |
|---|---|---|
| Installers | PowerShell and `.cmd` | Python |
| Services | own supervisor + Task Scheduler | systemd user services |
| llama.cpp | Windows CUDA zips | official Ubuntu CUDA archives, checked against GitHub's SHA-256 |
| Qwen3 8B / Llama 3.1 8B context | 32K | 24K, so they fit in 8 GB next to the desktop; on a full card the server retries with 16K, then 8K |
| Portal address | whole LAN, behind Windows Firewall | this PC only until you use `--lan`, because Ubuntu's firewall is off by default |
| Programs and data | `%LOCALAPPDATA%\K13` | `~/.local/share/k13` |

## Notes
- Settings live only in `.env` (gitignored, readable only by you). `scripts/k13ctl.py restart all` applies a change.
- `scripts/k13ctl.py stop all` frees the VRAM, e.g. for a game.
- If the portal is open to your LAN, set `SERVICE_CONTROLS_PIN` in `.env`, or `SERVICE_CONTROLS=off`.
- Tests: `.venv-ai/bin/python -m pip install pytest && .venv-ai/bin/python -m pytest ai/tests scripts/tests`
- Developer rules for AI assistants: [AGENTS.md](AGENTS.md).
