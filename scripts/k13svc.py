"""K13 service layer for Ubuntu: .env parsing, paths, and the systemd user services.

Two services run as *you* (systemd user units, no root):
  k13-chat-ai.service    ai/server.py, which starts and supervises llama-server (CUDA)
  k13-chat-web.service   the Streamlit portal
Each unit runs `k13ctl.py _run <svc>`, which builds the command line and environment from .env (re-read on every
start) and then *becomes* that program. systemd restarts it after a failure, stops its whole process group (the
llama-server child too) and appends its output to logs/<svc>.log.

The K13 is only used as a database: the portal reads its Qdrant over the LAN.
Standard library + psutil only (and psutil is optional, so the installer can import this before the venv exists).
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import psutil
except ImportError:  # the system Python, before the installer has made .venv
    psutil = None

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_FILE = Path(os.getenv("K13_ENV_FILE") or (BASE_DIR / ".env"))
LOG_DIR = BASE_DIR / "logs"
UNIT_DIR = Path(os.getenv("XDG_CONFIG_HOME") or (Path.home() / ".config")) / "systemd" / "user"
EXIT_CONFIG = 78   # EX_CONFIG: a wrong .env or a missing install. systemd does not retry it.
DEFAULT_CHAT_MODEL = "ornith-ai/Ornith-1.5-9B-GGUF:Q4_K_M"
# The default before Ornith, and the .env.example line that named it: adopt_default_model() looks for that line
OLD_CHAT_MODEL = "Qwen/Qwen3-8B-GGUF:Q4_K_M"
OLD_MODEL_NOTE = f"# For an 8 GB card (RTX 4060): {OLD_CHAT_MODEL} (default, ~7 GB of VRAM with its 24K context),"
MODEL_NOTE = f"# For an 8 GB card (RTX 4060): {DEFAULT_CHAT_MODEL} (default, ~6.5 GB of VRAM with its 32K context),"


# ==============================================================================
# .env  (parsed, never executed)
# ==============================================================================
def read_env(path: Path = ENV_FILE) -> Dict[str, str]:
    out: Dict[str, str] = {}
    try:
        text = path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return out
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
            v = v[1:-1]
        out[k] = v
    return out


class Env:
    """KEY lookups: .env first, then the real environment, then the default. Blank counts as unset.

    .env wins over the environment on purpose: a service restarted from the portal inherits the portal's
    environment, which holds the values from when the portal started, not your latest .env edits."""

    def __init__(self, path: Path = ENV_FILE):
        self.path = path
        self.values = read_env(path)

    def get(self, key: str, default: str = "") -> str:
        v = self.values.get(key) or os.environ.get(key) or ""
        v = v or str(default)
        return os.path.expanduser(os.path.expandvars(v)) if v else v

    def flag(self, key: str, default: str = "off") -> bool:
        return self.get(key, default).strip().lower() in ("on", "1", "true", "yes")


def set_env_value(key: str, value: str, comment: str = "", path: Path = ENV_FILE) -> None:
    """Set KEY=VALUE in .env: replaces the last existing line for KEY, or appends it."""
    lines = path.read_text(encoding="utf-8-sig").splitlines() if path.exists() else []
    if re.search(r"\s", value):
        value = f'"{value}"'
    hits = [i for i, l in enumerate(lines) if re.match(rf"\s*{re.escape(key)}\s*=", l)]
    if hits:
        lines[hits[-1]] = f"{key}={value}"
    else:
        lines += ["", *([f"# {comment}"] if comment else []), f"{key}={value}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def adopt_default_model(path: Path = ENV_FILE) -> str:
    """Move a .env made when Qwen3 8B was the default to the new default. Returns what happened ("" = nothing to do).

    Only a .env that still has the old template's note is changed, and the note is updated with it, so this happens
    once: choosing Qwen3 8B again later sticks. A model you set yourself is kept."""
    text = path.read_text(encoding="utf-8-sig") if path.exists() else ""
    if OLD_MODEL_NOTE not in text:
        return ""
    path.write_text(text.replace(OLD_MODEL_NOTE, MODEL_NOTE), encoding="utf-8")
    current = read_env(path).get("CHAT_MODEL")
    if current != OLD_CHAT_MODEL:
        return f"The default chat model is now {DEFAULT_CHAT_MODEL}. Yours stays {current}." if current else ""
    set_env_value("CHAT_MODEL", DEFAULT_CHAT_MODEL, path=path)
    return (f"Chat model in .env changed from {OLD_CHAT_MODEL} to the new default, {DEFAULT_CHAT_MODEL}. "
            "To go back, set CHAT_MODEL in .env and run scripts/k13ctl.py restart ai.")


def data_home() -> Path:
    return Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share"))


def venv_python(venv: Path) -> Path:
    return venv / "bin" / "python"


@dataclass
class Config:
    env: Env
    home: Path            # K13_HOME: installed binaries (llama.cpp) and, by default, the data folder
    data: Path            # K13_DATA_DIR
    gguf: Path
    llama_bin: Path
    ai_python: Path
    py: Path              # project venv (portal, k13ctl)
    ai_port: str
    ai_host: str
    web_port: str
    k13_host: str         # the K13 on the LAN (Qdrant)


def load_config(path: Path = ENV_FILE) -> Config:
    e = Env(path)
    home = Path(e.get("K13_HOME", data_home() / "k13"))
    data = Path(e.get("K13_DATA_DIR", home / "data"))
    ai_py = e.get("AI_PYTHON")
    return Config(
        env=e, home=home, data=data,
        gguf=Path(e.get("LLAMA_MODELS_DIR", data / "gguf")),
        llama_bin=Path(e.get("LLAMA_SERVER_BIN", home / "llama.cpp" / "llama-server")),
        ai_python=Path(ai_py) if ai_py else venv_python(BASE_DIR / ".venv-ai"),
        py=venv_python(BASE_DIR / ".venv"),
        ai_port=e.get("AI_PORT", "11434"), ai_host=e.get("AI_HOST", "127.0.0.1"),
        web_port=e.get("WEB_PORT", "8501"),
        k13_host=e.get("K13_HOST", ""),
    )


def qdrant_url(cfg: Config) -> str:
    """The K13's Qdrant: QDRANT_URL, else http://K13_HOST:6333 ("" when neither is set)."""
    return cfg.env.get("QDRANT_URL", f"http://{cfg.k13_host}:6333" if cfg.k13_host else "").rstrip("/")


# ==============================================================================
# Services
# ==============================================================================
@dataclass(frozen=True)
class Service:
    key: str
    name: str

    @property
    def unit(self) -> str:
        return f"k13-chat-{self.key}.service"


SERVICES: Dict[str, Service] = {
    "ai": Service("ai", "AI server (llama.cpp on CUDA)"),
    "web": Service("web", "Web portal"),
}
START_ORDER = ["ai", "web"]


class ConfigError(RuntimeError):
    pass


def _need(path: Path, what: str, fix: str) -> None:
    if not path.exists():
        raise ConfigError(f"{what} not found: {path} ({fix})")


def build(key: str, cfg: Optional[Config] = None) -> Tuple[List[str], Dict[str, str], Path]:
    """(argv, environment, working directory) for one service, from the current .env."""
    cfg = cfg or load_config()
    e = cfg.env
    env = dict(os.environ)
    env.update(PYTHONUNBUFFERED="1", PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    for d in (cfg.data, LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)

    if key == "ai":
        _need(cfg.ai_python, "AI server Python", "run python3 scripts/install.py or set AI_PYTHON in .env")
        cfg.gguf.mkdir(parents=True, exist_ok=True)
        env.update({
            "CHAT_MODEL": e.get("CHAT_MODEL", DEFAULT_CHAT_MODEL),
            "LLAMA_SERVER_BIN": str(cfg.llama_bin),
            "LLAMA_MODELS_DIR": str(cfg.gguf),
            "LLAMA_PORT": e.get("LLAMA_PORT", "8081"),
            "LLAMA_EXTRA_ARGS": e.get("LLAMA_EXTRA_ARGS"),
            "LLAMA_DEVICE": e.get("LLAMA_DEVICE"),
            "EMBED_MODEL": e.get("EMBED_MODEL"),
            "EMBED_PORT": e.get("EMBED_PORT", "8083"),
            "LLM_THINKING": e.get("LLM_THINKING", "off"),
            "MAX_NEW_TOKENS": e.get("MAX_NEW_TOKENS", "2048"),
            "SWITCH_ALLOW_CPU": e.get("SWITCH_ALLOW_CPU", "off"),
            "HF_TOKEN": e.get("HF_TOKEN"),
            "EXTRA_MODEL_DIRS": e.get("EXTRA_MODEL_DIRS"),
            "SERVER_HOST": cfg.ai_host, "SERVER_PORT": cfg.ai_port,
        })
        return [str(cfg.ai_python), str(BASE_DIR / "ai" / "server.py")], env, BASE_DIR

    if key == "web":
        _need(cfg.py, "Project venv", "run python3 scripts/install.py")
        env.update({
            "QDRANT_URL": qdrant_url(cfg),
            "OLLAMA_HOST": e.get("AI_URL", f"http://127.0.0.1:{cfg.ai_port}"),
            "QDRANT_COLLECTION": e.get("QDRANT_COLLECTION", "rss_articles"),
            "DEFAULT_MODEL": e.get("CHAT_MODEL", DEFAULT_CHAT_MODEL),
            "TOP_K_MAX": e.get("TOP_K_MAX", "100"),
            "SERVICE_CONTROLS": e.get("SERVICE_CONTROLS", "on"),
            "SERVICE_CONTROLS_PIN": e.get("SERVICE_CONTROLS_PIN"),
            "QUERY_STATS_LOG": e.get("QUERY_STATS_LOG", cfg.data / "query_stats.jsonl"),
        })
        argv = [str(cfg.py), "-m", "streamlit", "run", "app.py", "--server.port", cfg.web_port,
                "--server.address", e.get("WEB_HOST", "127.0.0.1"), "--server.headless", "true",
                "--browser.gatherUsageStats", "false", "--theme.base", "dark"]
        return argv, env, BASE_DIR / "web"

    raise ConfigError(f"unknown service '{key}' ({'|'.join(SERVICES)})")


def missing_install(key: str, cfg: Optional[Config] = None) -> Optional[str]:
    """Why a service cannot start (its program is not installed), or None."""
    try:
        cfg = cfg or load_config()
        path = {"ai": cfg.ai_python, "web": cfg.py}[key]
        return None if path.exists() else f"{path} not found"
    except Exception as ex:  # noqa: BLE001
        return str(ex)


def log_path(key: str) -> Path:
    return LOG_DIR / f"{key}.log"


def _rotate(path: Path, max_bytes: int = 20 * 2**20) -> None:
    """Keep one old copy. The log is copied and emptied, not renamed: systemd already has it open for appending."""
    try:
        if path.stat().st_size > max_bytes:
            shutil.copyfile(path, path.with_suffix(".log.1"))
            os.truncate(path, 0)
    except OSError:
        pass


def run_service(key: str) -> int:
    """What the systemd unit executes: turn this process into the service. Returns only when it cannot start."""
    _rotate(log_path(key))
    try:
        argv, env, cwd = build(key)
        print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} [k13ctl] starting: {' '.join(argv)}", flush=True)
        os.chdir(cwd)
        os.execve(argv[0], argv, env)
    except (ConfigError, OSError) as ex:
        print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} [k13ctl] error: cannot start {key}: {ex}", flush=True)
    return EXIT_CONFIG


# ==============================================================================
# systemd user units
# ==============================================================================
def _unit_quote(s) -> str:
    """One ExecStart word: quoted, with systemd's own specials (% and $) escaped."""
    s = str(s).replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%").replace("$", "$$")
    return f'"{s}"'


def unit_text(key: str) -> str:
    svc = SERVICES[key]
    py = venv_python(BASE_DIR / ".venv")
    log = str(log_path(key)).replace("%", "%%")
    return f"""# Written by scripts/install.py. Settings live in {str(ENV_FILE).replace("%", "%%")}, not here.
[Unit]
Description=K13 Chat: {svc.name}
StartLimitIntervalSec=300
StartLimitBurst=5

[Service]
Type=exec
ExecStart={_unit_quote(py)} {_unit_quote(BASE_DIR / "scripts" / "k13ctl.py")} _run {key}
StandardOutput=append:{log}
StandardError=inherit
Restart=on-failure
RestartSec=10
RestartPreventExitStatus={EXIT_CONFIG}
KillMode=mixed
TimeoutStopSec=30

[Install]
WantedBy=default.target
"""


def systemctl(*args: str, timeout: float = 90) -> subprocess.CompletedProcess:
    """`systemctl --user ...`. Never raises: a missing systemctl or a timeout comes back as a failed result."""
    env = dict(os.environ)
    env.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")   # not set in some ssh / cron shells
    cmd = ["systemctl", "--user", *args]
    try:
        return subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=timeout, env=env)
    except (OSError, subprocess.TimeoutExpired) as ex:
        return subprocess.CompletedProcess(cmd, 1, "", str(ex))


def install_units() -> Tuple[bool, str]:
    """Write both units and enable them, so they start when you log in."""
    UNIT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)   # systemd opens the log files before our code runs
    for key, svc in SERVICES.items():
        (UNIT_DIR / svc.unit).write_text(unit_text(key), encoding="utf-8")
    for args in (["daemon-reload"], ["enable", *(s.unit for s in SERVICES.values())]):
        r = systemctl(*args)
        if r.returncode != 0:
            return False, (r.stderr or r.stdout).strip()
    return True, f"{', '.join(s.unit for s in SERVICES.values())} in {UNIT_DIR}"


def remove_units() -> None:
    systemctl("disable", "--now", *(s.unit for s in SERVICES.values()))
    for svc in SERVICES.values():
        (UNIT_DIR / svc.unit).unlink(missing_ok=True)
    systemctl("daemon-reload")
    systemctl("reset-failed", *(s.unit for s in SERVICES.values()))


def autostart() -> str:
    """When the services start by themselves: 'at boot', 'at login' or 'off'."""
    if systemctl("is-enabled", SERVICES["ai"].unit).stdout.strip() != "enabled":
        return "off"
    return "at boot" if Path("/var/lib/systemd/linger", _user()).exists() else "at login"


def _user() -> str:
    import pwd
    return pwd.getpwuid(os.getuid()).pw_name


def control(action: str, key: str, wait: bool = True) -> Tuple[bool, str]:
    """start | stop | restart one service. wait=False only queues the job, so the portal can restart itself."""
    if key not in SERVICES or action not in ("start", "stop", "restart"):
        return False, f"unknown action or service: {action} {key}"
    svc = SERVICES[key]
    if not (UNIT_DIR / svc.unit).exists():
        return False, f"{key} is not installed: run python3 scripts/install.py"
    if action != "stop":
        why = missing_install(key)
        if why:
            return False, f"{key} is not installed: {why}"
        systemctl("reset-failed", svc.unit)   # a service that gave up may be started again by hand
    r = systemctl(*([] if wait else ["--no-block"]), action, svc.unit)
    if r.returncode != 0:
        return False, f"{key}: {(r.stderr or r.stdout).strip()}"
    done = {"start": "started", "stop": "stopped", "restart": "restarted"}[action]
    return True, f"{key} {done if wait else action + ' queued'}"


def human_duration(secs: float) -> str:
    secs = int(secs)
    if secs < 0:
        return ""
    d, rem = divmod(secs, 86400)
    h, rem = divmod(rem, 3600)
    m, s = divmod(rem, 60)
    if d:
        return f"{d}d {h}h"
    if h:
        return f"{h}h {m}m"
    return f"{m}m {s}s" if m else f"{s}s"


def tree_rss(proc) -> Optional[int]:
    if proc is None:
        return None
    total = 0
    try:
        for p in [proc, *proc.children(recursive=True)]:
            try:
                total += p.memory_info().rss
            except psutil.Error:
                pass
    except psutil.Error:
        return None
    return total


_PROPS = ("ActiveState", "SubState", "MainPID", "NRestarts", "ExecMainStatus", "ExecMainCode", "ActiveEnterTimestampMonotonic")


def status(key: str, cfg: Optional[Config] = None) -> dict:
    """{'state': active|activating|inactive|failed|not-installed|unknown, 'pid', 'uptime', 'memory', 'restarts', ...}"""
    svc = SERVICES[key]
    out = {"key": key, "name": svc.name, "state": "unknown", "pid": None, "restarts": 0, "last_exit": None,
           "uptime": "", "memory": None, "log": str(log_path(key))}
    if not (UNIT_DIR / svc.unit).exists():
        return {**out, "state": "not-installed", "error": "run python3 scripts/install.py"}
    r = systemctl("show", svc.unit, "-p", ",".join(_PROPS), timeout=10)
    if r.returncode != 0:
        return {**out, "error": (r.stderr or r.stdout).strip()}
    p = dict(l.split("=", 1) for l in r.stdout.splitlines() if "=" in l)
    state = p.get("ActiveState", "unknown")
    out["state"] = {"deactivating": "activating", "reloading": "active"}.get(state, state)
    out["restarts"] = int(p.get("NRestarts") or 0)
    pid = int(p.get("MainPID") or 0)
    if state == "active" and pid:
        out["pid"] = pid
        out["uptime"] = human_duration(time.monotonic() - int(p.get("ActiveEnterTimestampMonotonic") or 0) / 1e6)
        if psutil:
            try:
                out["memory"] = tree_rss(psutil.Process(pid))
            except psutil.Error:
                pass
    elif state != "inactive" and p.get("ExecMainCode") not in (None, "", "0"):   # not after a normal stop
        out["last_exit"] = int(p.get("ExecMainStatus") or 0)
    if out["state"] in ("inactive", "failed"):
        why = missing_install(key, cfg)
        if why:
            out["state"], out["error"] = "not-installed", why
    return out


# ==============================================================================
# Logs
# ==============================================================================
_LEVELS = {
    "err": re.compile(r"error|exception|traceback|critical|fatal|failed", re.I),
    "warning": re.compile(r"error|exception|traceback|critical|fatal|failed|warn", re.I),
}


def tail(path: Path, lines: int = 100, level: str = "") -> List[str]:
    """Last `lines` lines of a log (optionally only error / warning lines)."""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            want = lines * (40 if level in _LEVELS else 1)
            block, data = 65536, b""
            while size > 0 and data.count(b"\n") <= want:
                step = min(block, size)
                size -= step
                f.seek(size)
                data = f.read(step) + data
                block *= 2
    except OSError:
        return []
    out = data.decode("utf-8", errors="replace").splitlines()
    if level in _LEVELS:
        out = [l for l in out if _LEVELS[level].search(l)]
    return out[-lines:]


# ==============================================================================
# Helpers shared by the installer scripts
# ==============================================================================
def say(msg: str) -> None:
    print(f"[*] {msg}", flush=True)


def ok(msg: str) -> None:
    print(f"\033[32m[+] {msg}\033[0m" if sys.stdout.isatty() else f"[+] {msg}", flush=True)


def warn(msg: str) -> None:
    print(f"\033[33m[!] {msg}\033[0m" if sys.stdout.isatty() else f"[!] {msg}", flush=True)


def die(msg: str) -> None:
    sys.exit(f"[!] ERROR: {msg}")
