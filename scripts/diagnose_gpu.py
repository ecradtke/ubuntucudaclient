#!/usr/bin/env python3
"""Why does the chat model run on the CPU instead of the NVIDIA GPU, and is the K13 reachable?
Read-only: it changes nothing. Paste the whole output when asking for help."""
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import k13svc as k  # noqa: E402


def title(text: str) -> None:
    print(f"\n===== {text} =====")


def show(cmd: list, last: int = 0) -> str:
    """Run a command and print its output, indented (only the last lines when `last` is set)."""
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=60)
        out, code = (r.stdout + r.stderr).strip(), r.returncode
    except (OSError, subprocess.TimeoutExpired) as ex:
        out, code = str(ex), 1
    for line in out.splitlines()[-last:]:
        print(f"    {line}")
    if code:
        print(f"    (exit code {code})")
    return out


def main() -> None:
    cfg = k.load_config()
    title("System")
    try:
        print("OS:", platform.freedesktop_os_release().get("PRETTY_NAME"), "| kernel", platform.release())
    except OSError:
        print("OS:", platform.platform())
    print("glibc:", platform.libc_ver()[1], "(the CUDA release of llama.cpp needs 2.39, Ubuntu 24.04)")
    ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    print(f"RAM: {ram:.1f} GB")

    title("NVIDIA driver")
    loaded = Path("/proc/driver/nvidia/version")
    print("kernel module:", loaded.read_text().splitlines()[0] if loaded.exists() else "NOT loaded")
    if not loaded.exists():
        print("    Install the driver (sudo ubuntu-drivers install) and reboot. If it is installed: Secure Boot blocks it "
              "until its key\n    is enrolled (sudo mokutil --import /var/lib/shim-signed/mok/MOK.der, reboot, Enroll MOK).")
        if shutil.which("mokutil"):
            show(["mokutil", "--sb-state"])
    if shutil.which("nvidia-smi"):
        show(["nvidia-smi", "--query-gpu=index,name,driver_version,memory.used,memory.total,utilization.gpu,"
              "temperature.gpu,pstate", "--format=csv"])
        print("Programs using the GPU (the desktop and browser take VRAM from the chat model):")
        show(["nvidia-smi"], last=15)
    else:
        print("[!] nvidia-smi not found: the NVIDIA driver is not installed.")

    title("llama.cpp (chat engine)")
    if cfg.llama_bin.exists():
        folder = cfg.llama_bin.parent
        build = folder / "K13_BUILD"
        print(f"binary: {cfg.llama_bin}   build: {build.read_text().strip() if build.exists() else '?'}")
        libs = sorted(p.name for p in folder.glob("libcu*.so*"))
        print("CUDA runtime libraries:", ", ".join(libs) or "none here")
        cuda = folder / "libggml-cuda.so"
        if cuda.exists():
            missing = [l.strip() for l in subprocess.run(["ldd", str(cuda)], capture_output=True, text=True).stdout.splitlines()
                       if "not found" in l]
            print("missing libraries of the CUDA backend:", "; ".join(missing) or "none")
        print("devices llama.cpp sees:")
        if not re.search(r"(CUDA|Vulkan)\d+:", show([str(cfg.llama_bin), "--list-devices"], last=8)):
            print("[!] No GPU: fix the driver above, or reinstall with python3 scripts/install_llama.py")
        for line in k.tail(k.LOG_DIR / "llama-server.log", 15):
            print("    log:", line)
    else:
        print(f"[!] llama-server not found at {cfg.llama_bin}: run python3 scripts/install_llama.py")

    title("What the running AI server reports (/healthz)")
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{cfg.ai_port}/healthz", timeout=20) as r:
            d = json.load(r)
        for key in ("status", "current_model", "llm_pipeline", "llm_device_name", "llm_gpu_layers", "llm_gpu_buffers_mib",
                    "llm_max_context", "llm_hardware", "available_devices", "llm_fallback_reason", "llm_error", "embed_url",
                    "embed_model", "embed_hardware", "embed_error"):
            print(f"{key:22s} {json.dumps(d.get(key))}")
        for line in d.get("llm_device_log") or []:
            print("   ", line)
    except (OSError, ValueError):
        print("not answering (stopped or still starting? scripts/k13ctl.py status)")

    title(f"The K13 ({cfg.k13_host or 'K13_HOST not set'})")
    for name, base in (("Qdrant", k.qdrant_url(cfg)), ("Embeddings", k.embed_url(cfg))):
        try:
            with urllib.request.urlopen(f"{base}/healthz", timeout=5):
                print(f"OK      {name} {base}")
        except (OSError, ValueError) as ex:
            print(f"FAILED  {name} {base or '(no address)'}: {ex}")
    print("If one fails, scripts/k13ctl.py k13 prints the fix.")

    title("Recent device and error lines (logs/ai.log)")
    pat = re.compile(r"CUDA|failed|fallback|error|offloaded|using device|out of memory|\[llama\] Ready|\[embed\]")
    for line in [l for l in k.tail(k.log_path("ai"), 4000) if pat.search(l)][-25:]:
        print(line)


if __name__ == "__main__":
    main()
