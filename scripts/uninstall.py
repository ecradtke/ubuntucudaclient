#!/usr/bin/env python3
"""Stop the K13 Chat services and remove their systemd units and the menu entry. Data (models, .env) is kept."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import k13svc as k  # noqa: E402
from desktop_launcher import ENTRY  # noqa: E402

if __name__ == "__main__":
    if input("Stop the K13 Chat services and remove them from systemd? Data stays. [y/N] ").strip().lower() != "y":
        sys.exit(0)
    k.remove_units()
    ENTRY.unlink(missing_ok=True)
    cfg = k.load_config()
    k.ok(f"Removed. Data is still in {cfg.data} and llama.cpp in {cfg.home} (delete them by hand if you want them gone).")
