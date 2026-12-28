#!/usr/bin/env python3
"""Pull the latest code, refresh the Python packages and the systemd units, and restart the services."""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import k13svc as k  # noqa: E402

if __name__ == "__main__":
    # The rest runs in a new process, so it uses the code that was just pulled
    if sys.argv[1:] != ["--after-pull"]:
        k.say("Pulling the latest code...")
        if subprocess.call(["git", "-C", str(k.BASE_DIR), "pull", "--ff-only"]) != 0:
            k.die("git pull failed (local changes?). Fix it, then run this again.")
        sys.exit(subprocess.call([sys.executable, __file__, "--after-pull"]))

    from install import make_venv
    if msg := k.adopt_default_model():
        k.ok(f"{msg} It is downloaded when the ai service starts.")
    good = make_venv(k.BASE_DIR / ".venv", k.BASE_DIR / "web" / "requirements.txt", upgrade=True)
    if not k.load_config().env.get("AI_PYTHON"):
        good &= make_venv(k.BASE_DIR / ".venv-ai", k.BASE_DIR / "ai" / "requirements.txt", upgrade=True)
    if not good:
        k.warn("Some Python packages were not updated (see the error above).")
    done, msg = k.install_units()
    if not done:
        k.die(msg)
    for key in k.START_ORDER:
        done, msg = k.control("restart", key)
        good &= done
        (k.ok if done else k.warn)(msg)
    k.say("llama.cpp is upgraded separately: python3 scripts/install_llama.py")
    sys.exit(0 if good else 1)
