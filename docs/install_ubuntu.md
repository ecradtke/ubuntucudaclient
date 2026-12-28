# K13 Chat on Ubuntu: install guide

For an Ubuntu PC with an NVIDIA GPU (written for an RTX 4060, 8 GB). This PC runs the chat model on the GPU, embeds the questions on the CPU and
serves the portal. The **K13**, on Ubuntu with [ubuntu2](https://github.com/ecradtke/ubuntu2), is used only for its Qdrant database.

## 1. Prerequisites
1. **Ubuntu 24.04 or newer.** llama.cpp's CUDA release needs it. On 22.04, see [Ubuntu 22.04](#ubuntu-2204).
2. **NVIDIA driver:**
   ```bash
   sudo ubuntu-drivers install
   sudo reboot
   nvidia-smi          # should list the RTX 4060
   ```
   With Secure Boot on, Ubuntu asks for a password during the install and shows a blue *MOK management* screen on the next boot: choose
   **Enroll MOK** and type that password, or the driver will not load. You do **not** need the CUDA toolkit.
3. **Packages:** `sudo apt install git python3-venv`

## 2. The K13's Qdrant
ubuntu2 opens Qdrant to your network by default, so normally you only need the K13's address: run `hostname -I` on the K13.

From this PC, `curl http://<the K13's address>:6333/healthz` should answer. If it does not, on the K13:
- `/opt/fetch42/.env` must have `QDRANT_BIND=0.0.0.0`. After a change: `cd /opt/fetch42 && ./scripts/k13ctl.sh restart qdrant`
- if `sudo ufw status` says **active**: `sudo ufw prepend allow from <this PC's address> to any port 6333 proto tcp`

Qdrant has no password: every device on your network can read and change it, so keep this to a private home network.

### If you opened port 11434 on the K13
An earlier version of this guide had you open the K13's AI server. That is no longer used; close it again **on the K13**:
```bash
cd /opt/fetch42
nano .env                                  # set OV_HOST=127.0.0.1
./scripts/k13ctl.sh restart openvino
```
That alone closes the port to the network. If you also added the firewall rules, remove them (ufw says so if a rule does not exist):
```bash
sudo ufw delete allow from <this PC's address> to any port 11434 proto tcp
sudo ufw delete deny 11434/tcp
```
If ufw was off before you followed that guide, `sudo ufw disable` turns it off again. If it was on, leave it on.

## 3. Install
```bash
git clone https://github.com/ecradtke/ubuntucudaclient.git ~/k13chat
cd ~/k13chat
python3 scripts/install.py       # creates .env and stops
nano .env                        # set K13_HOST to the K13's address from step 2
python3 scripts/install.py       # also downloads the models (~6 GB) and loads the chat model
scripts/k13ctl.py k13            # Qdrant reachable, and do the vectors match?
scripts/k13ctl.py test
```
Run it as your normal user, without `sudo`. It creates `.venv` (portal) and `.venv-ai` (AI server), downloads llama.cpp's CUDA 12 build (about
800 MB with the CUDA libraries) into `~/.local/share/k13/llama.cpp`, and starts two systemd user services.

Options: `--lan` (open the portal to your network), `--boot` (start at boot instead of at login), `--launcher` (menu entry), `--cuda 13`
(driver 580 or newer), `--skip-llama`, `--units-only`.

With `--lan` and ufw switched on, also allow the port, using your own network's range:
`sudo ufw allow from 192.168.0.0/16 to any port 8501 proto tcp`

## 4. What fits in 8 GB
The question embeddings run on the CPU, so the chat model has the GPU to itself. Its weights, the KV cache and the work buffers must all fit in VRAM. The Ubuntu desktop and the browser use some of it too. These are estimates
from the model sizes, not measurements on your card:

| Model | Context | VRAM | |
|---|---|---|---|
| Ornith 1.5 9B | 32K | ~6.5 GB | default |
| Qwen3 8B | 24K | ~7 GB | |
| Llama 3.1 8B | 24K | ~7 GB | |
| Gemma 4 E4B | 32K | ~6 GB | check it with `scripts/k13ctl.py probe` |
| Qwen3 4B, Phi-4 Mini, Gemma 3 4B | 32K | ~5 GB | faster, and leaves room for other programs |
| Gemma 3 12B, Qwen3 14B | | 10-12 GB | do **not** fit |

If a model runs out of VRAM while loading, the server retries with a 16K and then an 8K context; `scripts/k13ctl.py status` shows the size in use
(`ctx`). After closing whatever used the VRAM, `scripts/k13ctl.py restart ai` goes back to the full context. `scripts/k13ctl.py probe` checks that
answers are right at growing prompt sizes. The context sizes are in `CHAT_MODELS` in `ai/llama_chat.py`.

Change the model on the **Model Switcher** page (until the next restart), or set `CHAT_MODEL` in `.env` and restart `ai`.

### If you installed when Qwen3 8B was the default
Run `git pull`, then `python3 scripts/install.py`. It changes `CHAT_MODEL` in your `.env` from Qwen3 8B to Ornith once, downloads it and loads it.
A different model that you set yourself is kept. To free the 5 GB of the old model: `rm -r ~/.local/share/k13/data/gguf/qwen3-8b-gguf`

## 5. Everyday commands
| What | Command |
|---|---|
| Status | `scripts/k13ctl.py status` |
| Start, stop, restart | `scripts/k13ctl.py restart ai` (`ai`, `web`, `all`) |
| Logs | `scripts/k13ctl.py logs ai` |
| GPU (VRAM, load, temperature) | `scripts/k13ctl.py gpu` |
| Qdrant on the K13, and the vector check | `scripts/k13ctl.py k13` |
| Smoke test | `scripts/k13ctl.py test` |
| Update code and packages | `python3 scripts/update.py` |
| Upgrade llama.cpp | `python3 scripts/install_llama.py` |
| Uninstall (keeps data) | `python3 scripts/uninstall.py` |

`systemctl --user status k13-chat-ai k13-chat-web` works too.

## 6. Troubleshooting
Start with `python3 scripts/diagnose_gpu.py`.

- **`nvidia-smi` fails, or llama.cpp lists no device:** the driver is not loaded. Reinstall it as in step 1, and check the Secure Boot step.
- **"out of memory" while loading:** `nvidia-smi` lists what uses the VRAM. Close it, or pick a 4B model.
- **Search fails or finds nothing useful:** `scripts/k13ctl.py k13` checks that Qdrant answers, then embeds a few stored articles again and
  compares them with their stored vectors. A low similarity means the K13 uses another embedding model: set `EMBED_MODEL` in `.env` here to the
  GGUF of the K13's `EMBED_MODEL` (for `BAAI/bge-small-en-v1.5` that is `CompendiumLabs/bge-small-en-v1.5-gguf:F16`) and restart `ai`.
- **`Failed to connect to bus`:** run the scripts from a normal login (desktop, console or ssh), not from `su` or `sudo`.
- **The services stop when you log out of ssh:** `python3 scripts/install.py --boot`, or `sudo loginctl enable-linger $USER`.
- **Two NVIDIA GPUs:** set `LLAMA_DEVICE=CUDA1` in `.env` to use the second one.

## Ubuntu 22.04
llama.cpp's CUDA release does not run on 22.04. Either use its Vulkan build, which is slower on NVIDIA
(`sudo apt install libvulkan1`, then `python3 scripts/install_llama.py --backend vulkan`), or
[build llama.cpp with CUDA yourself](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md) and set `LLAMA_SERVER_BIN` in `.env`.
