# K13 Chat on Ubuntu: install guide

For an Ubuntu PC with an NVIDIA GPU (written for an RTX 4060, 8 GB). This PC runs the chat model and the portal; search uses the **K13** over
your LAN (its Qdrant and its embedding model). The K13 runs Ubuntu too, with [ubuntu2](https://github.com/ecradtke/ubuntu2).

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

## 2. Let this PC use the K13
Do this **on the K13**, in the folder where ubuntu2 is installed (`/opt/fetch42` in its guide).

1. Set these in the K13's `.env` (`nano /opt/fetch42/.env`):
   ```
   OV_HOST=0.0.0.0
   QDRANT_BIND=0.0.0.0
   ```
   ubuntu2 ships with `OV_HOST=127.0.0.1`, which keeps the AI server (embeddings) to the K13 itself. `QDRANT_BIND=0.0.0.0` is already its default.
2. Restart both and note the K13's address:
   ```bash
   cd /opt/fetch42
   ./scripts/k13ctl.sh restart openvino
   ./scripts/k13ctl.sh restart qdrant
   ./scripts/k13ctl.sh status
   hostname -I
   ```
3. **Limit port 11434 to this PC.** It has no password: anyone who can reach it can use the K13's models and switch them. Run `hostname -I` on
   *this* PC for its address (reserve that address in your router so it stays the same), then check the K13's firewall with `sudo ufw status`.

   If it says **inactive**, these commands block only port 11434 and leave ssh, the portal and the share as they are:
   ```bash
   sudo ufw default allow incoming
   sudo ufw allow from <this PC's address> to any port 11434 proto tcp
   sudo ufw deny 11434/tcp
   sudo ufw enable
   ```
   If it says **active**, only add the two ports this PC needs, and leave the default policy alone:
   ```bash
   sudo ufw prepend allow from <this PC's address> to any port 11434 proto tcp
   sudo ufw prepend allow from <this PC's address> to any port 6333 proto tcp
   ```
   The order matters: ufw uses the first rule that matches.

From this PC, `curl http://<the K13's address>:11434/healthz` should now answer. After the install, `scripts/k13ctl.py k13` checks both ports.

## 3. Install
```bash
git clone https://github.com/ecradtke/ubuntucudaclient.git ~/k13chat
cd ~/k13chat
python3 scripts/install.py       # creates .env and stops
nano .env                        # set K13_HOST to the K13's address from step 2
python3 scripts/install.py
scripts/k13ctl.py logs ai        # the first start downloads the chat model (~5 GB)
scripts/k13ctl.py test
```
Run it as your normal user, without `sudo`. It creates `.venv` (portal) and `.venv-ai` (AI server), downloads llama.cpp's CUDA 12 build (about
800 MB with the CUDA libraries) into `~/.local/share/k13/llama.cpp`, and starts two systemd user services.

Options: `--lan` (open the portal to your network), `--boot` (start at boot instead of at login), `--launcher` (menu entry), `--cuda 13`
(driver 580 or newer), `--skip-llama`, `--units-only`.

With `--lan` and ufw switched on, also allow the port, using your own network's range:
`sudo ufw allow from 192.168.0.0/16 to any port 8501 proto tcp`

## 4. What fits in 8 GB
The weights, the KV cache and the work buffers must all fit in VRAM. The Ubuntu desktop and the browser use some of it too. These are estimates
from the model sizes, not measurements on your card:

| Model | Context | VRAM | |
|---|---|---|---|
| Qwen3 8B | 24K | ~7 GB | default |
| Llama 3.1 8B | 24K | ~7 GB | |
| Gemma 4 E4B | 32K | ~6 GB | check it with `scripts/k13ctl.py probe` |
| Qwen3 4B, Phi-4 Mini, Gemma 3 4B | 32K | ~5 GB | faster, and leaves room for other programs |
| Gemma 3 12B, Qwen3 14B | | 10-12 GB | do **not** fit |

If a model runs out of VRAM while loading, the server retries with a 16K and then an 8K context; `scripts/k13ctl.py status` shows the size in use
(`ctx`). After closing whatever used the VRAM, `scripts/k13ctl.py restart ai` goes back to the full context. `scripts/k13ctl.py probe` checks that
answers are right at growing prompt sizes. The context sizes are in `CHAT_MODELS` in `ai/llama_chat.py`.

Change the model on the **Model Switcher** page, or set `CHAT_MODEL` in `.env` and restart `ai`.

## 5. Everyday commands
| What | Command |
|---|---|
| Status | `scripts/k13ctl.py status` |
| Start, stop, restart | `scripts/k13ctl.py restart ai` (`ai`, `web`, `all`) |
| Logs | `scripts/k13ctl.py logs ai` |
| GPU (VRAM, load, temperature) | `scripts/k13ctl.py gpu` |
| Link to the K13 | `scripts/k13ctl.py k13` |
| Smoke test | `scripts/k13ctl.py test` |
| Update code and packages | `python3 scripts/update.py` |
| Upgrade llama.cpp | `python3 scripts/install_llama.py` |
| Uninstall (keeps data) | `python3 scripts/uninstall.py` |

`systemctl --user status k13-chat-ai k13-chat-web` works too.

## 6. Troubleshooting
Start with `python3 scripts/diagnose_gpu.py`.

- **`nvidia-smi` fails, or llama.cpp lists no device:** the driver is not loaded. Reinstall it as in step 1, and check the Secure Boot step.
- **"out of memory" while loading:** `nvidia-smi` lists what uses the VRAM. Close it, or pick a 4B model.
- **Search says the K13 is not reachable:** `scripts/k13ctl.py k13` prints which part failed and the fix.
  On the K13, `./scripts/k13ctl.sh status` shows whether its services run. If this PC's address changed, update the ufw rule there.
- **`Failed to connect to bus`:** run the scripts from a normal login (desktop, console or ssh), not from `su` or `sudo`.
- **The services stop when you log out of ssh:** `python3 scripts/install.py --boot`, or `sudo loginctl enable-linger $USER`.
- **Two NVIDIA GPUs:** set `LLAMA_DEVICE=CUDA1` in `.env` to use the second one.

## Ubuntu 22.04
llama.cpp's CUDA release does not run on 22.04. Either use its Vulkan build, which is slower on NVIDIA
(`sudo apt install libvulkan1`, then `python3 scripts/install_llama.py --backend vulkan`), or
[build llama.cpp with CUDA yourself](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md) and set `LLAMA_SERVER_BIN` in `.env`.
