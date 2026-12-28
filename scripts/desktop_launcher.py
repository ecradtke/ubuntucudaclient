#!/usr/bin/env python3
"""Add "K13 Chat" to the applications menu; it opens the portal in your browser. --remove takes it away again."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import k13svc as k  # noqa: E402

ENTRY = k.data_home() / "applications" / "k13-chat.desktop"

if __name__ == "__main__":
    if "--remove" in sys.argv[1:]:
        ENTRY.unlink(missing_ok=True)
        k.ok("Menu entry removed.")
        sys.exit(0)
    port = k.load_config().web_port
    ENTRY.parent.mkdir(parents=True, exist_ok=True)
    ENTRY.write_text("[Desktop Entry]\nType=Application\nName=K13 Chat\nComment=Chat portal on this PC's NVIDIA GPU\n"
                     f"Exec=xdg-open http://localhost:{port}/\nIcon=applications-internet\nTerminal=false\n"
                     "Categories=Network;\n", encoding="utf-8")
    k.ok(f'Added: search for "K13 Chat" in the applications menu (opens http://localhost:{port}).')
