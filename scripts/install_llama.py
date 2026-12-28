#!/usr/bin/env python3
"""Install (or upgrade) llama.cpp's llama-server for the NVIDIA GPU: the chat engine of the K13 AI server.

Downloads an official prebuilt Ubuntu release from github.com/ggml-org/llama.cpp into K13_HOME/llama.cpp (default
~/.local/share/k13/llama.cpp). No compiler and no CUDA toolkit needed: each CUDA release comes as two archives, the
programs (llama-<tag>-bin-ubuntu-cuda-<ver>-x64.tar.gz) and the CUDA runtime libraries (cudart-llama-<tag>-...), and
both go into the same folder. Restarts the AI server afterwards. Safe to run again to upgrade.

    python3 scripts/install_llama.py                    CUDA 12 build (NVIDIA driver 525 or newer)
    python3 scripts/install_llama.py --cuda 13          CUDA 13 build (NVIDIA driver 580 or newer)
    python3 scripts/install_llama.py --backend vulkan   slower than CUDA, but also runs on Ubuntu 22.04
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import k13svc as k  # noqa: E402

API = "https://api.github.com/repos/ggml-org/llama.cpp/releases"
MIN_GLIBC = {"cuda": (2, 39), "vulkan": (2, 35), "cpu": (2, 35)}   # what the release builds are linked against


def github(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "k13-installer", "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def pick_assets(releases: list, backend: str, cuda: str, arch: str):
    """(release, program archive, CUDA runtime archive or None) of the newest release that has the build."""
    if backend == "cuda":
        name = rf"bin-ubuntu-cuda-{cuda}\.[\d.]+-{arch}\.tar\.gz$"
    else:
        name = rf"bin-ubuntu-{'vulkan-' if backend == 'vulkan' else ''}{arch}\.tar\.gz$"
    for rel in releases:
        if rel.get("draft"):
            continue
        find = lambda prefix: next((a for a in rel["assets"] if re.match(prefix + r"[\w.]+-" + name, a["name"])), None)
        main, runtime = find("llama-"), find("cudart-llama-") if backend == "cuda" else None
        if main and (runtime or backend != "cuda"):
            return rel, main, runtime
    return None


def download(asset: dict, folder: Path) -> Path:
    """Download a release asset (three tries) and check it against the SHA-256 GitHub publishes for it."""
    out = folder / asset["name"]
    k.say(f"Downloading {asset['browser_download_url']} ({asset['size'] / 2**20:.0f} MB)")
    req = urllib.request.Request(asset["browser_download_url"], headers={"User-Agent": "k13-installer"})
    for attempt in (1, 2, 3):
        sha = hashlib.sha256()
        try:
            with urllib.request.urlopen(req, timeout=60) as r, open(out, "wb") as f:
                while chunk := r.read(1 << 20):
                    sha.update(chunk)
                    f.write(chunk)
            want = asset.get("digest") or ""
            if want.startswith("sha256:") and want[7:] != sha.hexdigest():
                raise OSError("the file does not match GitHub's SHA-256")
            return out
        except OSError as ex:   # URLError and dropped connections are OSErrors
            if attempt == 3:
                raise
            k.warn(f"{ex}. Trying again...")
            time.sleep(3)
    raise AssertionError("unreachable")


def unpack(archive: Path, dest: Path) -> None:
    """Extract an archive without its top folder."""
    tmp = dest.parent / (archive.name + ".x")
    with tarfile.open(archive) as t:
        t.extractall(tmp, filter="data")
    top = next(p for p in tmp.iterdir() if p.is_dir())
    for p in top.iterdir():
        p.rename(dest / p.name)


def list_devices(binary: Path) -> str:
    try:
        r = subprocess.run([str(binary), "--list-devices"], capture_output=True, text=True, errors="replace", timeout=60)
        return (r.stdout + r.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as ex:
        return str(ex)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cuda", choices=("12", "13"), default="12", help="CUDA version of the build (default: %(default)s)")
    ap.add_argument("--backend", choices=("cuda", "vulkan", "cpu"), default="cuda", help="default: %(default)s")
    ap.add_argument("--ref", default="", help="llama.cpp release tag, e.g. b12939 (default: the newest with the build)")
    ap.add_argument("--no-restart", action="store_true", help="do not restart the AI server afterwards")
    a = ap.parse_args()

    arch = {"x86_64": "x64", "aarch64": "arm64"}.get(platform.machine())
    if not arch:
        k.die(f"llama.cpp has no prebuilt Ubuntu release for {platform.machine()}.")
    libc, ver = platform.libc_ver()
    if libc == "glibc" and tuple(map(int, ver.split(".")[:2])) < MIN_GLIBC[a.backend]:
        k.die(f"the prebuilt {a.backend} release needs Ubuntu {'24.04' if a.backend == 'cuda' else '22.04'} or newer"
              + (". On 22.04 use: python3 scripts/install_llama.py --backend vulkan" if a.backend == "cuda" else "."))

    k.say(f"Finding the {'release ' + a.ref if a.ref else 'newest llama.cpp release'} with an Ubuntu {a.backend} build...")
    try:
        releases = [github(f"{API}/tags/{a.ref}")] if a.ref else github(f"{API}?per_page=30")
    except (urllib.error.URLError, OSError, ValueError) as ex:
        k.die(f"cannot read the llama.cpp releases from GitHub: {ex}")
    hit = pick_assets(releases, a.backend, a.cuda, arch)
    if not hit:
        k.die("no llama.cpp release with that build. Pick one from https://github.com/ggml-org/llama.cpp/releases "
              "with --ref b####.")
    rel, program, runtime = hit
    k.ok(f"Using llama.cpp {rel['tag_name']}: {program['name']}")

    home = k.load_config().home
    home.mkdir(parents=True, exist_ok=True)
    target = home / "llama.cpp"
    # Build the new folder next to the old one and swap at the end, so a failed download breaks nothing
    with tempfile.TemporaryDirectory(prefix="llama-", dir=home) as tmpdir:
        tmp = Path(tmpdir)
        new = tmp / "new"
        new.mkdir()
        try:
            for asset in filter(None, (program, runtime)):
                unpack(download(asset, tmp), new)
        except (urllib.error.URLError, OSError, tarfile.TarError) as ex:
            k.die(f"download failed: {ex}. Run this again.")
        if not os.access(new / "llama-server", os.X_OK):
            k.die("llama-server was not in the downloaded archive.")
        label = f"cuda-{a.cuda}" if a.backend == "cuda" else a.backend
        (new / "K13_BUILD").write_text(f"{label} {rel['tag_name']}\n")
        if target.exists():
            shutil.move(target, tmp / "old")   # a running llama-server keeps its open files until the restart
        new.rename(target)

    binary = target / "llama-server"
    k.ok(f"Installed llama-server {rel['tag_name']} ({label}) in {target}")
    custom = k.load_config().llama_bin
    if custom != binary:
        k.warn(f"LLAMA_SERVER_BIN in .env points to {custom}, so that one is used. Leave it blank to use this one.")
    devices = list_devices(binary)
    print("\n".join("    " + line for line in devices.splitlines()[-8:]))
    if "libgomp" in devices:
        k.warn("llama.cpp needs one more Ubuntu package: sudo apt install libgomp1")
    elif a.backend == "cuda" and not re.search(r"CUDA\d+:", devices):
        k.warn("llama.cpp sees no CUDA GPU. Check the driver with nvidia-smi; python3 scripts/diagnose_gpu.py shows more.")
    if not a.no_restart and (k.UNIT_DIR / k.SERVICES["ai"].unit).exists():
        done, msg = k.control("restart", "ai")
        (k.ok if done else k.warn)(msg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
