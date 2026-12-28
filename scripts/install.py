#!/usr/bin/env python3
"""K13 Chat installer for Ubuntu with an NVIDIA GPU.

Installs the chat side of the K13 AI Hub: the AI server (llama.cpp CUDA build) and the Streamlit portal, as systemd
user services. Search reads the K13's Qdrant over the LAN. Run it as your normal user, not with sudo; it is safe to run again.

    python3 scripts/install.py               the first run creates .env and stops: set K13_HOST, then run it again
    python3 scripts/install.py --launcher    also add "K13 Chat" to the applications menu
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import k13svc as k  # noqa: E402

SCRIPTS = k.BASE_DIR / "scripts"


def run_script(name: str, *args: str) -> int:
    return subprocess.call([sys.executable, str(SCRIPTS / name), *args])


def check_gpu() -> None:
    smi = shutil.which("nvidia-smi")
    fix = "Install it with: sudo ubuntu-drivers install   then reboot (with Secure Boot on, finish the MOK prompt)."
    if not smi:
        k.warn(f"nvidia-smi not found: the NVIDIA driver is not installed. {fix}")
        return
    r = subprocess.run([smi, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                       capture_output=True, text=True, errors="replace")
    gpus = [g for g in r.stdout.splitlines() if g.strip()]
    if r.returncode != 0 or not gpus:
        k.warn(f"nvidia-smi does not see a GPU: {(r.stderr or r.stdout).strip()[:200]} {fix}")
    else:
        for g in gpus:
            k.ok(f"NVIDIA GPU: {g}")


def make_venv(venv: Path, requirements: Path, upgrade: bool = False) -> bool:
    """Create the venv if needed and install its packages. False when pip fails."""
    py = k.venv_python(venv)
    if not (py.exists() and subprocess.run([str(py), "-m", "pip", "--version"], capture_output=True).returncode == 0):
        k.say(f"Creating {venv.name}...")
        r = subprocess.run([sys.executable, "-m", "venv", "--clear", str(venv)], capture_output=True, text=True)
        if r.returncode != 0:
            k.die("Python cannot create virtual environments. Install the package and run this again:\n"
                  f"    sudo apt install python3-venv\n{(r.stderr or r.stdout).strip()[-300:]}")
    k.say(f"Installing {requirements.relative_to(k.BASE_DIR)} into {venv.name}...")
    return subprocess.call([str(py), "-m", "pip", "install", "-q", "--disable-pip-version-check",
                            *(["-U"] if upgrade else []), "-r", str(requirements)]) == 0


def is_up(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=3) as r:
            return r.status == 200
    except (urllib.error.URLError, OSError):
        return False


def download_models(cfg: k.Config) -> bool:
    """Download the chat and embedding models from .env that are not on disk yet, with a progress bar."""
    k.say(f"Chat model: {cfg.env.get('CHAT_MODEL', k.DEFAULT_CHAT_MODEL)}. Downloading what is missing (the default is ~6 GB)...")
    _, env, _ = k.build("ai", cfg)
    return subprocess.call([str(cfg.ai_python), str(k.BASE_DIR / "ai" / "download_models.py")], env=env) == 0


def check_chat_model(cfg: k.Config, wait: int = 300) -> None:
    """Wait until the chat model is loaded and say where it runs."""
    k.say(f"Loading the chat model (up to {wait // 60} minutes)...")
    deadline = time.time() + wait
    d, state = {}, "loading"
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{cfg.ai_port}/healthz", timeout=20) as r:
                d = json.load(r)
            state = (d.get("model_switch") or {}).get("state")
        except (OSError, ValueError):
            pass   # not answering for a moment
        if state in ("ready", "error"):
            break
        time.sleep(3)
    if state == "ready":
        where = d.get("llm_hardware")
        (k.ok if where == "GPU" else k.warn)(
            f"{d.get('current_model')} is loaded on the {where} with a {d.get('llm_max_context'):,}-token context"
            + ("" if where == "GPU" else ". It should be on the GPU: run python3 scripts/diagnose_gpu.py"))
    elif state == "error":
        k.warn(f"The chat model did not load: {d['model_switch'].get('error')}")
    else:
        k.warn("The chat model is still loading. Watch it with: scripts/k13ctl.py logs ai")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cuda", choices=("12", "13"), default="12", help="llama.cpp build: 12 (default, driver 525+) or 13 (driver 580+)")
    ap.add_argument("--skip-llama", action="store_true", help="do not install llama.cpp")
    ap.add_argument("--units-only", action="store_true", help="only rewrite the systemd user units")
    ap.add_argument("--lan", action="store_true", help="let other devices on your network open the portal (WEB_HOST=0.0.0.0)")
    ap.add_argument("--boot", action="store_true", help="start at boot, before you log in (may ask for your password)")
    ap.add_argument("--launcher", action="store_true", help='add "K13 Chat" to the applications menu')
    a = ap.parse_args()

    if os.geteuid() == 0:
        k.die("run this as your normal user, without sudo: the services belong to you.")
    if sys.version_info < (3, 10):
        k.die("Python 3.10 or newer is needed.")

    # 1. .env
    if not k.ENV_FILE.exists():
        shutil.copyfile(k.BASE_DIR / ".env.example", k.ENV_FILE)
        k.ENV_FILE.chmod(0o600)
        k.ok(f"Created {k.ENV_FILE}")
        print(f"    Set K13_HOST in it to the K13's LAN address:  nano {shlex.quote(str(k.ENV_FILE))}\n"
              "    Then run this again:  python3 scripts/install.py")
        return 0
    k.ENV_FILE.chmod(0o600)   # it may hold a Hugging Face token

    if a.units_only:
        done, msg = k.install_units()
        (k.ok if done else k.die)(msg)
        return 0
    if msg := k.adopt_default_model():
        k.ok(msg)
    if a.lan:
        k.set_env_value("WEB_HOST", "0.0.0.0")
    cfg = k.load_config()
    if not k.qdrant_url(cfg):
        k.die(f"K13_HOST is not set in {k.ENV_FILE}. Put the K13's LAN address there (e.g. K13_HOST=192.168.4.50).")

    # 2. Driver, Python environments, llama.cpp
    check_gpu()
    for d in (cfg.home, cfg.data, cfg.gguf, k.LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)
    if not make_venv(k.BASE_DIR / ".venv", k.BASE_DIR / "web" / "requirements.txt"):
        k.die("pip could not install web/requirements.txt (see the error above).")
    if cfg.env.get("AI_PYTHON"):
        k.say(f"Using your AI server Python: {cfg.ai_python}")
    elif not make_venv(k.BASE_DIR / ".venv-ai", k.BASE_DIR / "ai" / "requirements.txt"):
        k.die("pip could not install ai/requirements.txt (see the error above).")
    if a.skip_llama:
        k.say("Skipping llama.cpp.")
    elif cfg.llama_bin.exists():
        k.ok(f"llama.cpp already installed ({cfg.llama_bin}). Upgrade with: python3 scripts/install_llama.py")
    elif run_script("install_llama.py", "--cuda", a.cuda, "--no-restart") != 0:
        k.warn("llama.cpp was not installed; chat will not work until python3 scripts/install_llama.py succeeds.")

    # 3. Models, before the services start, so the download progress is visible here
    if not download_models(cfg):
        k.warn("The models were not downloaded (see the error above). The ai service tries again when it starts; "
               "watch it with scripts/k13ctl.py logs ai")

    # 4. systemd user services
    done, msg = k.install_units()
    if not done:
        k.die(f"systemd did not accept the services: {msg}\n    Run this from a normal login (desktop, console or ssh), "
              "not from su or sudo.")
    k.ok(msg)
    if a.boot and subprocess.call(["loginctl", "enable-linger"]) != 0:
        k.warn("could not turn on start at boot. Try: sudo loginctl enable-linger $USER")
    for key in k.START_ORDER:
        done, msg = k.control("restart", key)
        (k.ok if done else k.warn)(msg)
    if a.launcher:
        run_script("desktop_launcher.py")

    # 5. Check
    k.say("Waiting up to 2 minutes for the services...")
    urls = {"ai": f"http://127.0.0.1:{cfg.ai_port}/healthz", "web": f"http://127.0.0.1:{cfg.web_port}/"}
    up = {}
    for _ in range(30):
        up = {key: is_up(url) for key, url in urls.items()}
        if all(up.values()):
            break
        time.sleep(4)
    for key, good in up.items():
        (k.ok if good else k.warn)(f"{key} is {'up' if good else f'not answering yet: scripts/k13ctl.py logs {key}'}")
    if up["ai"]:
        check_chat_model(cfg)
    k.say("Checking the K13's Qdrant and the embeddings...")
    if run_script("k13ctl.py", "k13") != 0:
        k.warn("Search is not ready yet; chat works without it. Follow the message above, then: scripts/k13ctl.py k13")

    print(f"""
Next steps:
  Portal:         http://localhost:{cfg.web_port}
  Status:         scripts/k13ctl.py status      (services start by themselves {k.autostart()})
  Watch model:    scripts/k13ctl.py logs ai
  Test:           scripts/k13ctl.py test""")
    if cfg.env.get("WEB_HOST", "127.0.0.1") == "0.0.0.0":
        print(f"  From your LAN:  http://<this PC's address>:{cfg.web_port}   "
              f"(if ufw is on: sudo ufw allow from 192.168.0.0/16 to any port {cfg.web_port} proto tcp)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
