#!/usr/bin/env python3
"""Control the K13 Chat services on this Ubuntu PC.

    k13ctl status
    k13ctl {start|stop|restart} {ai|web|all}
    k13ctl logs {ai|web} [lines]   follow live in a console; piped, print the last lines
    k13ctl test            wait for the chat model, then embedding + chat smoke tests
    k13ctl k13             check the K13's Qdrant, and that questions are embedded like its articles
    k13ctl gpu             NVIDIA GPU: VRAM, load, temperature (nvidia-smi)
    k13ctl mem             memory per process (RAM + VRAM), leftover llama-servers
    k13ctl probe [--sizes 4000,12000]   chat answers at several prompt sizes (does the context fit in VRAM?)

The K13 is only used for its Qdrant database (its RSS sync fills it).
Run it as scripts/k13ctl.py (it switches to the project's .venv by itself).
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import k13svc as k  # noqa: E402

ALL = list(k.START_ORDER)
MATCH = 0.98   # cosine similarity; the K13's NPU rounds a little differently, another model or pooling is far below


def use_venv() -> None:
    """Re-run under the project's .venv (it has psutil) when started with the system Python."""
    py = k.venv_python(k.BASE_DIR / ".venv")
    if py.exists() and Path(sys.prefix).resolve() != py.parent.parent.resolve():
        os.execv(str(py), [str(py), str(Path(__file__).resolve()), *sys.argv[1:]])


def usage(code: int = 1):
    print(__doc__.strip())
    sys.exit(code)


def targets(name: str):
    if name == "all":
        return ALL
    if name not in k.SERVICES:
        sys.exit(f"[!] unknown service '{name}' ({'|'.join(ALL)}|all)")
    return [name]


def _get(url: str, timeout: float):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read() or b"null")


def health_line(cfg) -> None:
    print("\n--- health ---")
    try:
        d = _get(f"http://127.0.0.1:{cfg.ai_port}/healthz", 20)
        print(f"ai      : {d.get('status')} | chat: {d.get('llm_pipeline')} on {d.get('llm_hardware')} "
              f"({d.get('llm_device_name') or '?'}, layers {d.get('llm_gpu_layers') or '?'}) "
              f"{d.get('current_model')} ctx {d.get('llm_max_context')}")
        sw = d.get("model_switch") or {}
        print(f"          chat model {sw.get('state')} {sw.get('error') or ''}")
        if d.get("embed_loaded"):
            print(f"          embeddings: {d.get('embed_model') or '?'} on the {d.get('embed_hardware')}")
        else:
            print(f"[!] question embeddings not ready: {d.get('embed_error')}")
    except Exception:
        print("ai      : not responding yet (starting or loading the model: scripts/k13ctl.py logs ai)")


def cmd_status() -> None:
    cfg = k.load_config()
    for key in ALL:
        s = k.status(key, cfg)
        mem = f"{s['memory'] / 2**20:,.0f} MB" if s.get("memory") else ""
        extra = s.get("error") or (f"last exit {s['last_exit']}" if s["last_exit"] else "")
        print(f"{key:9s} {s['state']:13s} {('pid ' + str(s['pid'])) if s['pid'] else '':11s} {s['uptime']:9s} {mem:>10s}  {extra}")
        if s["state"] == "failed":
            errs = k.tail(k.log_path(key), 3, "err")
            if errs:
                print(f"{'':9s} last error: {errs[-1].strip()[:200]}   (more: scripts/k13ctl.py logs {key} 60)")
    print(f"{'autostart':9s} {k.autostart()}")
    health_line(cfg)


def _post(url: str, body: dict, timeout: float):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return _get(req, timeout)


def cosine(a, b) -> float:
    return sum(x * y for x, y in zip(a, b)) / ((math.hypot(*a) * math.hypot(*b)) or 1.0)


def article_text(p: dict) -> str:
    """The text the K13 embedded for an article (prompt_text in ubuntu2's rss/sync_freshrss.py)."""
    return f"Title: {p.get('title')}\nFeed: {p.get('feed')}\n\n{(p.get('text') or '')[:1800]}"


def check_vectors(cfg, q: str, coll: str, size) -> bool:
    """Embed a few stored articles again on this PC and compare with their vectors in Qdrant."""
    points = _post(f"{q}/collections/{coll}/points/scroll",
                   {"limit": 5, "with_payload": True, "with_vector": True}, 15)["result"]["points"]
    points = [p for p in points if isinstance(p.get("vector"), list) and (p.get("payload") or {}).get("text")]
    if not points:
        print("    No articles to compare yet.")
        return True
    print("[*] Question embeddings on this PC, compared with the stored articles")
    try:
        mine = _post(f"http://127.0.0.1:{cfg.ai_port}/api/embed", {"input": [article_text(p["payload"]) for p in points]},
                     120)["embeddings"]
    except Exception as e:
        print(f"[!] not checked, the embedding model is not ready: {e}\n"
              "    The first start downloads it (~220 MB). See scripts/k13ctl.py status, then run this again.")
        return False
    if len(mine[0]) != size:
        print(f"[!] This PC makes {len(mine[0])}-dim vectors, the collection has {size}: the K13 uses another embedding model.\n"
              "    Fix: set EMBED_MODEL in .env to the GGUF of the K13's EMBED_MODEL, then scripts/k13ctl.py restart ai.")
        return False
    scores = [cosine(a, p["vector"]) for a, p in zip(mine, points)]
    line = f"similarity {min(scores):.4f} to {max(scores):.4f} on {len(scores)} articles (1 = identical)"
    if min(scores) < MATCH:
        print(f"[!] {line}. Search results will be poor.\n"
              "    The K13 embeds articles differently from this PC: compare EMBED_MODEL in both .env files.")
        return False
    print(f"    OK: {line}")
    return True


def cmd_k13() -> int:
    """Is the K13's Qdrant reachable, and do our question vectors match its articles? Prints a fix for each failure."""
    cfg = k.load_config()
    q = k.qdrant_url(cfg)
    coll = cfg.env.get("QDRANT_COLLECTION", "rss_articles")
    if not q:
        print("[!] K13_HOST is not set in .env: put the K13's LAN address there (e.g. K13_HOST=192.168.4.50).")
        return 1
    print(f"[*] Qdrant on the K13: {q}")
    try:
        info = _get(f"{q}/collections/{coll}", 5).get("result") or {}
        vec = ((info.get("config") or {}).get("params") or {}).get("vectors") or {}
        size = vec.get("size") if isinstance(vec, dict) else None
        print(f"    OK: collection '{coll}', {info.get('points_count', '?')} points, {size or '?'} dims")
        return 0 if check_vectors(cfg, q, coll, size) else 1
    except Exception as e:
        print(f"[!] {e}\n    Fix, on the K13 in /opt/fetch42: QDRANT_BIND=0.0.0.0 in .env, then ./scripts/k13ctl.sh restart qdrant.\n"
              "    If ufw is on there: sudo ufw prepend allow from <this PC's address> to any port 6333 proto tcp\n"
              "    Here: check K13_HOST / QDRANT_URL in .env.")
        return 1


def cmd_gpu() -> int:
    sys.path.insert(0, str(k.BASE_DIR / "ai"))
    import nvidia  # noqa: E402
    gpus = nvidia.nvidia_smi(max_age=0)
    if not gpus:
        print("[!] nvidia-smi found no NVIDIA GPU. Install the driver (sudo ubuntu-drivers install) and reboot; "
              "python3 scripts/diagnose_gpu.py shows more.")
        return 1
    for g in gpus:
        print(f"GPU {g['index']}: {g['name']}  driver {g['driver']}  VRAM {g['vram_used_mb']:.0f}/{g['vram_total_mb']:.0f} MB  "
              f"load {g['util_pct']:.0f}%  {g['temp_c']:.0f} C  {g['power_w'] or 0:.0f} W")
    return 0


def cmd_logs(key: str, lines: int) -> None:
    path = k.log_path(key)
    if not path.exists():
        sys.exit(f"[!] no log yet: {path}")
    for line in k.tail(path, lines):
        print(line)
    if not sys.stdout.isatty():
        return
    with open(path, "rb") as f:   # follow, like journalctl -f
        f.seek(0, os.SEEK_END)
        try:
            while True:
                chunk = f.read()
                if chunk:
                    sys.stdout.write(chunk.decode("utf-8", errors="replace"))
                    sys.stdout.flush()
                else:
                    if path.stat().st_size < f.tell():   # rotated
                        f.seek(0)
                    time.sleep(0.5)
        except KeyboardInterrupt:
            pass


def run_py(script: str, *args: str) -> int:
    cfg = k.load_config()
    py = cfg.py if cfg.py.exists() else Path(sys.executable)
    return subprocess.call([str(py), str(k.BASE_DIR / script), *args],
                           env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"})


def main(argv) -> int:
    if not argv:
        argv = ["status"]
    cmd, rest = argv[0], argv[1:]
    if cmd in ("-h", "--help", "help"):
        usage(0)
    if cmd == "status":
        cmd_status()
    elif cmd in ("start", "stop", "restart"):
        if not rest:
            usage()
        ok_all = True
        for key in targets(rest[0]):
            ok, msg = k.control(cmd, key)
            ok_all &= ok
            print(("[+] " if ok else "[!] ") + msg)
        return 0 if ok_all else 1
    elif cmd == "logs":
        if not rest:
            usage()
        cmd_logs(targets(rest[0])[0], int(rest[1]) if len(rest) > 1 else 100)
    elif cmd == "_run":                 # internal: what the systemd units execute
        return k.run_service(targets(rest[0])[0])
    elif cmd == "test":
        cfg = k.load_config()
        return run_py("ai/smoke_test.py", "--url", f"http://127.0.0.1:{cfg.ai_port}", *rest)
    elif cmd == "k13":
        return cmd_k13()
    elif cmd == "gpu":
        return cmd_gpu()
    elif cmd == "mem":
        return run_py("ai/mem_report.py", k.load_config().ai_port)
    elif cmd == "probe":
        cfg = k.load_config()
        return run_py("ai/chat_probe.py", "--url", f"http://127.0.0.1:{cfg.ai_port}", *rest)
    else:
        usage()
    return 0


if __name__ == "__main__":
    use_venv()
    sys.exit(main(sys.argv[1:]) or 0)
