# K13 Chat for Ubuntu (llama.cpp CUDA chat on an NVIDIA GPU, search in the K13's Qdrant)

The chat side of the K13 AI Hub, tuned for an **RTX 4060 with 8 GB**. It runs natively on Ubuntu as two systemd user services (no Docker, no
root), and every script is Python. Ported from [gamingport](https://github.com/ecradtke/gamingport).

This PC runs the **chat model** on its GPU and turns each question into a search vector on its CPU. The **K13**, on Ubuntu with
[ubuntu2](https://github.com/ecradtke/ubuntu2), is used only for its **Qdrant database**, over the network.

```
 this PC (RTX 4060)                                                                     K13 (LAN)
 browser ─► web (Streamlit :8501) ─┬─► ai (AI server :11434) ─┬─ llama-server (:8081): chat on the GPU
                                   │                          └─ llama-server (:8083): question embeddings on the CPU
                                   └──────────────────────────────────────────────────► Qdrant :6333 (rss_articles)
```

## Quick start

You need Ubuntu 24.04 or newer, and the K13's address (`hostname -I` on the K13). ubuntu2 already opens Qdrant to your network, so there is
nothing to change on the K13.

```bash
sudo ubuntu-drivers install                 # NVIDIA driver; reboot afterwards, then nvidia-smi should list the card
sudo apt install git python3-venv
git clone https://github.com/ecradtke/ubuntucudaclient.git ~/k13chat
cd ~/k13chat
python3 scripts/install.py                  # the first run creates .env and stops
nano .env                                   # set K13_HOST to the K13's address
python3 scripts/install.py                  # installs everything and starts it
scripts/k13ctl.py logs ai                   # the first start downloads the models (~5.2 GB); Ctrl+C stops watching
scripts/k13ctl.py k13                       # is the K13's Qdrant reachable, and do the vectors match?
scripts/k13ctl.py test
```

Then open <http://localhost:8501>. The full guide (VRAM, search, troubleshooting) is [docs/install_ubuntu.md](docs/install_ubuntu.md).

## Services

| Service | What it is | Address |
|---|---|---|
| `ai` (`k13-chat-ai.service`) | `ai/server.py`: Ollama-style API. Starts and supervises llama.cpp's `llama-server` (official Ubuntu CUDA build), embeds questions with a second, CPU-only `llama-server`, reports VRAM / load / temperature from `nvidia-smi` | `127.0.0.1:11434` |
| `web` (`k13-chat-web.service`) | Streamlit portal: **Intelligence RAG**, **Model Switcher**, **k13ctl Services**, **Config (.env)** | `127.0.0.1:8501` |

## Scripts (`scripts/`)

| Script | Purpose |
|---|---|
| `install.py` | Installer, safe to run again. `--lan` opens the portal to your network, `--boot` starts it before you log in, `--launcher` adds a menu entry, `--cuda 13` picks the CUDA 13 build |
| `install_llama.py` | Install or upgrade llama.cpp's Ubuntu CUDA build and its CUDA runtime libraries |
| `k13ctl.py` | `status`, `start/stop/restart <ai\|web\|all>`, `logs <svc>`, `test`, `k13`, `gpu`, `mem`, `probe` |
| `diagnose_gpu.py` | Read-only report on why the model is not on the GPU, and whether the K13's Qdrant is reachable |
| `update.py` | `git pull`, refresh the Python packages and units, restart |
| `desktop_launcher.py` | Add "K13 Chat" to the applications menu |
| `uninstall.py` | Stop and remove the services (data kept) |
| `k13svc.py` | The service layer the others share: `.env`, paths, systemd units |

## Notes
- Search works only if questions are embedded exactly like the articles: `BAAI/bge-base-en-v1.5` with mean pooling, as in ubuntu2.
  `scripts/k13ctl.py k13` embeds a few stored articles again and compares them with their vectors in Qdrant.
- Qwen3 8B and Llama 3.1 8B run with a 24K context, so they fit in 8 GB next to the desktop. If VRAM runs out while loading, the server retries
  with 16K, then 8K.
- The portal opens on this PC only until you run `python3 scripts/install.py --lan`: Ubuntu's firewall is off by default.
- Programs, models and data are in `~/.local/share/k13`.
- Settings live only in `.env` (gitignored, readable only by you). `scripts/k13ctl.py restart all` applies a change.
- `scripts/k13ctl.py stop all` frees the VRAM, e.g. for a game.
- If the portal is open to your LAN, set `SERVICE_CONTROLS_PIN` in `.env`, or `SERVICE_CONTROLS=off`.
- Tests: `.venv-ai/bin/python -m pip install pytest && .venv-ai/bin/python -m pytest ai/tests scripts/tests`
- Developer rules for AI assistants: [AGENTS.md](AGENTS.md).
