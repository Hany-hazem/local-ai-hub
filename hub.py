"""AI hub: a library of local models and the device each runs on (4070 Ti, 3060 or CPU).

Library: ~/.config/ai-hub/models.json (written with defaults on first run; edit it to add models).
Kinds of runner:
  llama    the hub runs a server itself (llama-server unless "exe" says another, e.g. whisper-server); the device is set by
           CUDA_VISIBLE_DEVICES (GPU UUID), plus "gpu_args"/"cpu_args" (default -ngl 999 / -ngl 0)
  strata   Strata on 8180, started by the meter (AEGIS / Agentic modes); on the 4070 Ti; Agentic uses the 3060 too
  systemd  a user unit; moving it writes <unit>.d/ai-hub-gpu.conf (CUDA_VISIBLE_DEVICES) and restarts it
  external a server the hub only watches (its port), never starts or stops
  none     no server yet: shown, not runnable
A model's "port" is where it really listens (hub-run models use internal 28xxx ports). Apps call the hub's "ports":
each listens on a fixed address and forwards to the model wired to it, so a port can be rewired without apps changing.
"locked": true shows a model without letting the hub move or stop it (it belongs to other work).
"""
import threading
import contextlib, json, os, subprocess
from pathlib import Path

import psutil

CONF = Path(os.environ.get("AI_HUB_DIR", Path.home() / ".config/ai-hub"))
LIBRARY, PLACEMENT = CONF / "models.json", CONF / "placement.json"
UNITS = Path.home() / ".config/systemd/user"
LLAMA = os.environ.get("LLAMA_SERVER", str(Path.home() / "projects/llama.cpp/build/bin/llama-server"))
GUARDS = str(Path.home() / "ai-models/guards/gguf")
HFHUB = str(Path.home() / "ai-models/unsloth/hub")
WHISPER = str(Path.home() / ".unsloth/whisper.cpp/build/bin/whisper-server")  # Unsloth's CUDA build of whisper.cpp 1.9.6
COMMON = ["--host", "127.0.0.1", "--no-webui", "-lv", "2", "-fa", "on", "--metrics"]  # -lv 2: prompts never logged
AEGIS_JUDGE = ["-c", "49152", "--parallel", "8", "-ctk", "q4_0", "-ctv", "q4_0"]  # the AEGIS profile: 8 slots x 6K

DEFAULT = {
    "devices": {"4070": {"name": "RTX 4070 Ti SUPER", "uuid": "GPU-c491d361-e7d8-7de8-5306-a147e39c3f6b"},
                "3060": {"name": "RTX 3060", "uuid": "GPU-e2212871-568f-7fe9-8bd2-21142cbdc56c"},
                "cpu": {"name": "CPU / RAM"}},
    "models": [
        {"id": "strata", "name": "Qwen4-35B-A3B (Strata)", "kind": "language", "port": 8180, "run": "strata",
         "devices": ["4070"], "vram_mib": 11000, "note": "Agentic mode uses the 3060 too: as a second engine from 4 slots on, as a helper below. Sizes its expert cache to the free memory."},
        {"id": "judge1", "name": "Qwen3Guard-Gen-4B", "kind": "judge", "port": 28182, "run": "llama", "devices": ["4070", "3060", "cpu"],
         "vram_mib": 5600, "args": ["-m", f"{GUARDS}/Qwen3Guard-Gen-4B.Q6_K.gguf", *AEGIS_JUDGE]},
        {"id": "judge2", "name": "Nemotron 3.5 Content Safety", "kind": "judge", "port": 28183, "run": "llama", "devices": ["4070", "3060", "cpu"],
         "vram_mib": 5000, "args": ["-m", f"{GUARDS}/Nemotron-3.5-Content-Safety.Q6_K.gguf", *AEGIS_JUDGE]},
        {"id": "qwen35", "name": "Qwen3.5-4B", "kind": "language", "port": 28184, "run": "systemd", "unit": "aegis-qwen35.service", "metrics": True,
         "devices": ["4070", "3060", "cpu"], "vram_mib": 4600, "note": "Used by the LAYA trial. On the CPU it is much slower."},
        {"id": "laya", "name": "LAYA classifier", "kind": "decision", "port": 18185, "run": "systemd", "unit": "aegis-laya-gpu.service",
         "devices": ["4070", "3060"], "vram_mib": 400, "metrics": True, "note": "AEGIS calls this one. Needs a GPU (its ONNX model requires CUDA)."},
        {"id": "kokoro", "name": "Kokoro + MMS speech", "kind": "voice out", "socket": "/run/user/1000/kokoro-tts.sock", "run": "systemd",
         "unit": "kokoro-tts.service", "devices": ["4070", "3060"], "vram_mib": 800},
        {"id": "bge", "name": "bge-small-en-v1.5", "kind": "embeddings", "port": 28185, "run": "llama", "devices": ["4070", "3060", "cpu"],
         "vram_mib": 300, "args": ["-m", f"{HFHUB}/models--unsloth--bge-small-en-v1.5-GGUF/snapshots/395309658a295cc893b3aa279136ce84f472fc62/bge-small-en-v1.5-f16.gguf",
                                   "--embeddings", "-c", "2048"]},
        {"id": "egemma", "name": "EmbeddingGemma 2", "kind": "embeddings", "port": 28186, "run": "llama", "devices": ["4070", "3060", "cpu"],
         "vram_mib": 1500, "args": ["-m", f"{HFHUB}/models--unsloth--embeddinggemma-2-GGUF/snapshots/ba3888272494be64ed88c9eb536ddc61a1be73d5/embeddinggemma-2-BF16.gguf",
                                    "--embeddings", "-c", "8192"]},
        {"id": "whisper", "name": "Whisper large-v3", "kind": "voice in", "port": 28190, "run": "llama", "devices": ["4070", "3060", "cpu"],
         "vram_mib": 4000, "exe": WHISPER, "common": ["--host", "127.0.0.1"], "gpu_args": [], "cpu_args": ["-ng"],
         "args": ["-m", f"{HFHUB}/models--unslothai--whisper-large-v3-GGUF/snapshots/7936f98dd65c1d1ae75948911cdcee6b0fa717cb/whisper-large-v3.bin",
                  "--inference-path", "/v1/audio/transcriptions", "-l", "auto", "--convert", "-t", "8"],
         "note": "OpenAI /v1/audio/transcriptions; any language, best for Arabic; mp3/ogg/m4a via ffmpeg. CPU: ~7 s for 5 s of speech."},
        {"id": "qwen3asr", "name": "Qwen3-ASR 0.6B", "kind": "voice in", "port": 28191, "run": "llama", "devices": ["4070", "3060", "cpu"],
         "vram_mib": 1800, "args": ["-m", f"{HFHUB}/models--unslothai--Qwen3-ASR-0.6B-GGUF/snapshots/a663ee7cae110eead2f1236fbceb48960abf880f/Qwen3-ASR-0.6B-Q8_0.gguf",
                                    "--mmproj", f"{HFHUB}/models--unslothai--Qwen3-ASR-0.6B-GGUF/snapshots/a663ee7cae110eead2f1236fbceb48960abf880f/mmproj-Qwen3-ASR-0.6B-Q8_0.gguf",
                                    "-c", "8192"],
         "text_prefix": r"language [A-Za-z]+<asr_text>", "note": "OpenAI /v1/audio/transcriptions (llama-server); very fast (0.14 s for 5 s on a GPU), English best."},
    ],
    # The fixed addresses apps use. 8181 is the hub itself (dashboard + chat with per-agent keys).
    "ports": [
        {"port": 8181, "name": "Chat (Hermes, AEGIS)", "host": "0.0.0.0", "key": True, "model": "strata", "main": True},
        {"port": 8182, "name": "Judge 1 (AEGIS)", "host": "127.0.0.1", "key": False, "model": "judge1"},
        {"port": 8183, "name": "Judge 2 (AEGIS)", "host": "127.0.0.1", "key": False, "model": "judge2"},
        {"port": 8185, "name": "Embeddings, small", "host": "127.0.0.1", "key": False, "model": "bge"},
        {"port": 8186, "name": "Embeddings, Gemma", "host": "127.0.0.1", "key": False, "model": "egemma"},
        {"port": 8190, "name": "Speech to text", "host": "127.0.0.1", "key": False, "model": "whisper"},
    ]}
HOSTS = ("127.0.0.1", "0.0.0.0")


def _save(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    tmp.replace(path)


def library() -> dict:
    if not LIBRARY.exists():
        _save(LIBRARY, DEFAULT)
    return json.loads(LIBRARY.read_text())


def save_library(lib: dict) -> None:
    _save(LIBRARY, lib)


def placement() -> dict:
    """id -> {"device": last device, "on": should run (the hub starts it when it starts)}."""
    p = json.loads(PLACEMENT.read_text()) if PLACEMENT.exists() else {}
    return {k: v if isinstance(v, dict) else {"device": v, "on": True} for k, v in p.items()}


def wired(lib: dict, port: int) -> dict | None:
    """The model behind a hub port, or None (unwired, or no such port)."""
    sock = next((x for x in lib.get("ports", []) if x["port"] == port), None)
    return next((m for m in lib["models"] if sock and m["id"] == sock.get("model")), None)


def parse_port(lib: dict, body, port: int | None = None) -> dict:
    """A hub port from the dashboard (port=None: a new one); ValueError with the reason otherwise."""
    if not isinstance(body, dict):
        raise ValueError("body must be an object")
    new = port is None
    try:
        port = int(body["port"]) if new else port
    except (KeyError, TypeError, ValueError):
        raise ValueError("port: a number") from None
    if not 1024 <= port <= 65535:
        raise ValueError("port: 1024 to 65535")
    if any(m.get("port") == port for m in lib["models"]):
        raise ValueError(f"{port} is a model's own port")
    old = next((x for x in lib["ports"] if x["port"] == port), None)
    if new and old:
        raise ValueError(f"{port} is already a hub port")
    if new and listener(port):
        raise ValueError(f"something else already listens on {port}")
    model = body.get("model")
    if model is not None and not any(m["id"] == model and m.get("port") for m in lib["models"]):
        raise ValueError("model: one with a port, or none")
    host, key = body.get("host", "127.0.0.1"), body.get("key", False)
    if host not in HOSTS or not isinstance(key, bool):
        raise ValueError("host: 127.0.0.1 or 0.0.0.0; key: true or false")
    name = str(body.get("name") or (old or {}).get("name") or f"Port {port}").strip()[:40]
    out = {"port": port, "name": name, "host": host, "key": key, "model": model}
    if old and old.get("main"):  # 8181 serves the dashboard: only its model can change
        out = {**old, "model": model}
    return out


def gpus() -> dict:
    """uuid -> {total, used} MiB, and pid -> [(uuid, MiB)] from nvidia-smi; empty if it fails."""
    def q(what):
        out = subprocess.run(["nvidia-smi", f"--query-{what}", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
        return [[x.strip() for x in line.split(",")] for line in out.splitlines() if line.strip()]
    try:
        cards = {u: {"total": int(t), "used": int(m)} for u, t, m in q("gpu=uuid,memory.total,memory.used")}
        apps = {}
        for pid, u, m in q("compute-apps=pid,gpu_uuid,used_memory"):
            with contextlib.suppress(ValueError):
                apps.setdefault(int(pid), []).append((u, int(m)))
        return {"cards": cards, "apps": apps}
    except (OSError, subprocess.SubprocessError, ValueError):
        return {"cards": {}, "apps": {}}


def _tree(pid: int) -> list[int]:
    with contextlib.suppress(psutil.NoSuchProcess):
        p = psutil.Process(pid)
        return [pid, *(c.pid for c in p.children(recursive=True))]
    return []


def listeners() -> dict[int, int]:
    """Port -> pid for every listening port. One call reads every process on the PC (~25 ms of CPU): call it once, not per port."""
    return {c.laddr.port: c.pid for c in psutil.net_connections("tcp") if c.status == psutil.CONN_LISTEN and c.pid}


def listener(port: int) -> int | None:
    return listeners().get(port)


def unit_active(unit: str) -> bool:
    return subprocess.run(["systemctl", "--user", "is-active", "-q", unit]).returncode == 0


def main_pid(unit: str) -> int | None:
    out = subprocess.run(["systemctl", "--user", "show", "-p", "MainPID", "--value", unit], capture_output=True, text=True).stdout.strip()
    return int(out) if out.isdigit() and out != "0" else None


def status(lib: dict, g: dict) -> list[dict]:
    """Each model with up, its pids' GPU memory per device id, and where it runs (or would run)."""
    by_uuid = {d["uuid"]: k for k, d in lib["devices"].items() if "uuid" in d}
    place, out, listening = placement(), [], listeners()
    for m in lib["models"]:
        pid = main_pid(m["unit"]) if m["run"] == "systemd" else listening.get(m["port"]) if m.get("port") else None
        up = unit_active(m["unit"]) if m["run"] == "systemd" else pid is not None
        use = {}
        for p in _tree(pid) if pid else []:
            for u, mib in g["apps"].get(p, []):
                if u in by_uuid:
                    use[by_uuid[u]] = use.get(by_uuid[u], 0) + mib
        main = max(use, key=use.get) if use else ("cpu" if up else None)
        if m["id"] == "strata" and use:
            main = "4070"  # its helper cache can hold more on the 3060 than the 4070's share; Strata lives on the 4070
        out.append({**{k: m.get(k) for k in ("id", "name", "kind", "port", "socket", "run", "devices", "vram_mib", "locked", "note", "custom", "metrics", "args", "exe")},
                    "up": up, "pid": pid, "device": main if up else None, "use": use,
                    "want": place.get(m["id"], {}).get("device") if place.get(m["id"], {}).get("on") else None,
                    "last": place.get(m["id"], {}).get("device")})
    return out


def fits(lib: dict, g: dict, model: dict, device: str, reserved: int = 0) -> str | None:
    """None if the model fits the device now, else why not. reserved: MiB that models still loading there will take."""
    if device == "cpu":
        need = (model["vram_mib"] + reserved) << 20
        return None if psutil.virtual_memory().available > need + (4 << 30) else "not enough free RAM"
    card = g["cards"].get(lib["devices"][device]["uuid"])
    if card is None:
        return None  # nvidia-smi failed: let the model try
    free = card["total"] - card["used"] - reserved
    return None if free >= model["vram_mib"] + 300 else f"needs ~{model['vram_mib']:,} MiB, {free:,} MiB free" + (
        f" after the {reserved:,} MiB of models still loading there" if reserved else "")


def write_gpu_dropin(unit: str, uuid: str) -> None:
    """Pin a unit to a device ("" = no GPU). Through an EnvironmentFile, read after the unit's own, because a unit's
    EnvironmentFile (LAYA's gpu.env sets CUDA_VISIBLE_DEVICES) would beat a plain Environment= line."""
    d = UNITS / f"{unit}.d"
    d.mkdir(parents=True, exist_ok=True)
    env = CONF / "env" / f"{unit}.env"
    env.parent.mkdir(parents=True, exist_ok=True)
    env.write_text(f"CUDA_VISIBLE_DEVICES={uuid}\n")
    (d / "ai-hub-gpu.conf").write_text(f"# Written by Local AI Hub: the device this unit runs on.\n[Service]\n"
                                       f"Environment=CUDA_VISIBLE_DEVICES={uuid}\nEnvironmentFile={env}\n")
    subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)


def llama_cmd(lib: dict, m: dict, device: str) -> tuple[list[str], dict]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = lib["devices"][device].get("uuid", "")  # "" = no GPU at all for CPU
    exe = m.get("exe") or settings()["llama_server"]
    extra = m.get("cpu_args", ["-ngl", "0"]) if device == "cpu" else m.get("gpu_args", ["-ngl", "999"])
    return [exe, *m.get("common", COMMON), "--port", str(m["port"]), *m["args"], *extra], env


def start_llama(lib: dict, m: dict, device: str, logdir: Path) -> subprocess.Popen:
    cmd, env = llama_cmd(lib, m, device)
    with (logdir / f"hub-{m['id']}.log").open("w") as f:
        return subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, start_new_session=True, env=env)


_want_lock = threading.Lock()  # moves run in parallel threads: read-modify-write of placement.json must not lose one


def set_want(model_id: str, device: str | None) -> None:
    """device None = stopped (the last device is kept for the next start)."""
    with _want_lock:
        p = placement()
        p[model_id] = {"device": device or p.get(model_id, {}).get("device"), "on": device is not None}
        _save(PLACEMENT, p)


# ---------------------------------------------------------------- settings
SETTINGS, LAYOUTS = CONF / "settings.json", CONF / "layouts.json"
DEFAULT_SETTINGS = {
    "folders": [str(Path.home() / "ai-models"), str(Path.home() / ".cache/huggingface/hub")],
    "llama_server": LLAMA, "whisper_server": WHISPER, "strata_dir": str(Path.home() / "ai-models/Strata-new/terminal"),
    "monitor_seconds": 2,
    "crash_alerts": True,   # desktop notification when a model that should run stops
    "auto_restart": False,  # and start it again (at most 3 times in 10 minutes)
}
KINDS = ("language", "judge", "decision", "embeddings", "voice in", "voice out", "vision")


def settings() -> dict:
    return {**DEFAULT_SETTINGS, **(json.loads(SETTINGS.read_text()) if SETTINGS.exists() else {})}


def parse_settings(body) -> dict:
    """Settings from the dashboard; ValueError with the reason otherwise."""
    if not isinstance(body, dict):
        raise ValueError("body must be an object")
    out = settings()
    if "folders" in body:
        folders = [str(f).strip() for f in body["folders"] if str(f).strip()] if isinstance(body["folders"], list) else None
        if folders is None or len(folders) > 30 or not all(f.startswith("/") for f in folders):
            raise ValueError("folders: a list of absolute paths")
        out["folders"] = list(dict.fromkeys(folders))
    for k in ("llama_server", "whisper_server"):
        if k in body:
            p = Path(str(body[k]))
            if not (p.is_file() and os.access(p, os.X_OK)):
                raise ValueError(f"{k}: not an executable file")
            out[k] = str(p)
    if "strata_dir" in body:
        if not (Path(str(body["strata_dir"])) / ".venv/bin/python").exists():
            raise ValueError("strata_dir: needs .venv/bin/python inside (Strata's terminal folder)")
        out["strata_dir"] = str(body["strata_dir"])
    for k in ("crash_alerts", "auto_restart"):
        if k in body:
            if not isinstance(body[k], bool):
                raise ValueError(f"{k}: true or false")
            out[k] = body[k]
    if "monitor_seconds" in body:
        sec = float(body["monitor_seconds"])
        if not 0.5 <= sec <= 30:
            raise ValueError("monitor_seconds: 0.5 to 30")
        out["monitor_seconds"] = sec
    return out


def check_settings(s: dict) -> dict:
    """What the Settings page shows beside each value: does the folder exist, how much its drive has free; is each engine there."""
    import shutil
    folders = {}
    for f in s["folders"]:
        ok = os.path.isdir(f)
        folders[f] = {"exists": ok, "free": shutil.disk_usage(f).free if ok else None}
    return {"folders": folders,
            "llama_server": os.access(s["llama_server"], os.X_OK), "whisper_server": os.access(s["whisper_server"], os.X_OK),
            "strata_dir": (Path(s["strata_dir"]) / ".venv/bin/python").exists()}


def save_settings(s: dict) -> None:
    _save(SETTINGS, s)


# ---------------------------------------------------------------- model files on any drive
SKIP_DIRS = {"node_modules", ".git", "blobs", "__pycache__", ".venv", "venv", "lost+found"}


def scan(folders: list[str], limit_s: float = 8.0) -> list[dict]:
    """GGUF and whisper.cpp model files under the folders (symlinks followed, one entry per real file)."""
    import re, time
    t0, seen, out = time.time(), set(), []
    used = {a for m in library()["models"] for a in m.get("args", []) if isinstance(a, str) and a.startswith("/")}
    used_real = {os.path.realpath(a) for a in used}
    for root in folders:
        if not os.path.isdir(root):
            continue
        for d, dirs, files in os.walk(root, followlinks=True):
            dirs[:] = [x for x in dirs if x not in SKIP_DIRS and not x.startswith(".")]
            if d.count(os.sep) - root.count(os.sep) > 8 or time.time() - t0 > limit_s:
                dirs[:] = []
                continue
            mm = sorted(os.path.join(d, f) for f in files if f.lower().endswith(".gguf") and "mmproj" in f.lower())
            for f in files:
                low = f.lower()
                whisper = low.endswith(".bin") and ("whisper" in low or low.startswith("ggml-"))
                if not (low.endswith(".gguf") or whisper) or "mmproj" in low:
                    continue
                shard = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", low)
                if shard and shard.group(1) != "00001":
                    continue
                path = os.path.join(d, f)
                real = os.path.realpath(path)
                if real in seen or not os.path.isfile(real):
                    continue
                seen.add(real)
                size = os.path.getsize(real)
                if shard:  # a split model: add up its parts
                    size = sum(os.path.getsize(os.path.join(d, x)) for x in files if x.lower().startswith(low[:shard.start()]) and x.lower().endswith(".gguf"))
                if size < 20 << 20:  # headers, stubs, partial downloads: not a model
                    continue
                out.append({"path": path, "name": f, "size": size, "engine": "whisper" if whisper else "llama",
                            "mmproj": mm, "in_library": path in used or real in used_real,
                            "kind": "embeddings" if "embed" in low or "bge" in low else "voice in" if whisper or "asr" in low
                            else "judge" if "guard" in low or "safety" in low else "language"})
    return sorted(out, key=lambda x: (x["in_library"], x["name"].lower()))


def _slug(name: str, taken: set) -> str:
    import re
    base = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:30] or "model"
    out, n = base, 2
    while out in taken:
        out, n = f"{base}-{n}", n + 1
    return out


def free_internal_port(lib: dict) -> int:
    taken = {m.get("port") for m in lib["models"]} | {x["port"] for x in lib.get("ports", [])}
    for p in range(28200, 29000):
        if p not in taken and not listener(p):
            return p
    raise ValueError("no free internal port in 28200-28999")


def log_tail(m: dict, logdir: Path, lines: int = 200) -> str:
    """The end of a model's own log: the hub's file for models it starts, the journal for systemd units."""
    if m["run"] == "systemd":
        return subprocess.run(["journalctl", "--user", "-u", m["unit"], "-n", str(lines), "--no-pager", "-o", "short-iso"],
                              capture_output=True, text=True, timeout=10).stdout
    f = logdir / (f"start-{m['port']}.log" if m["run"] in ("strata", "external") else f"hub-{m['id']}.log")
    if not f.exists():
        return ""
    with f.open("rb") as h:  # read only the end: logs of long runs get big
        h.seek(max(0, f.stat().st_size - 200_000))
        return "\n".join(h.read().decode(errors="replace").splitlines()[-lines:])


def why_failed(m: dict, logdir: Path) -> str:
    """The last useful log line of a model that should run but exited: what the card shows."""
    return reason(log_tail(m, logdir, 60))


def reason(log: str) -> str:
    """Why a server stopped, from its log: out of memory first (the usual cause), then the last error line."""
    import re
    lines = log.splitlines()
    clean = lambda line: re.sub(r"^[\d.]+ [EWI] ", "", line.strip())[:300]
    for line in lines:
        if re.search(r"out of memory|cudaMalloc failed", line, re.I):
            size = re.search(r"allocating ([\d.]+ MiB)", log)
            return "out of GPU memory" + (f" (it asked for {size.group(1)} more)" if size else "") + ": lower the context, use a smaller KV type, or fewer GPU layers"
    bad = re.compile(r"error|fatal|abort|failed to|segmentation|terminate|already in use", re.I)
    for line in reversed(lines):
        if bad.search(line) and "DEPRECATED" not in line:
            return clean(line)
    return "it exited without an error in its log (killed from outside, or the system ran out of memory)"


def parse_new_model(lib: dict, body) -> dict:
    """A library entry for a model file; ValueError with the reason otherwise."""
    import re, shlex
    if not isinstance(body, dict):
        raise ValueError("body must be an object")
    name = str(body.get("name", "")).strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 _.()+-]{0,47}", name):
        raise ValueError("name: 1-48 letters, digits, space and _ . ( ) + -")
    path = Path(str(body.get("path", "")))
    engine = body.get("engine", "llama")
    if not path.is_absolute() or not path.is_file() or path.suffix.lower() not in (".gguf", ".bin"):
        raise ValueError("path: an existing .gguf (or whisper .bin) file")
    if engine not in ("llama", "whisper"):
        raise ValueError("engine: llama or whisper")
    kind = body.get("kind", "language")
    if kind not in KINDS:
        raise ValueError(f"kind: one of {', '.join(KINDS)}")
    devices = [d for d in body.get("devices", ["4070", "3060", "cpu"]) if d in lib["devices"]]
    if not devices:
        raise ValueError("devices: at least one of " + ", ".join(lib["devices"]))
    try:
        extra = shlex.split(str(body.get("args", "")))
    except ValueError as e:
        raise ValueError(f"args: {e}") from None
    if {"--port", "--host", "-m", "--model"} & set(extra):
        raise ValueError("args: the hub sets --port, --host and the model file itself")
    size_mib = path.stat().st_size >> 20
    try:
        ctx = int(body.get("ctx") or 8192)
        vram = int(body.get("vram_mib") or size_mib * 1.1 + 600)
    except (TypeError, ValueError):
        raise ValueError("ctx and vram_mib: numbers") from None
    if not 256 <= ctx <= 1_048_576 or not 50 <= vram <= 200_000:
        raise ValueError("ctx: 256 to 1,048,576; vram_mib: 50 to 200,000")
    m = {"id": _slug(name, {x["id"] for x in lib["models"]}), "name": name, "kind": kind, "port": free_internal_port(lib),
         "run": "llama", "devices": devices, "vram_mib": vram, "custom": True}
    if engine == "whisper":
        m |= {"exe": settings()["whisper_server"], "common": ["--host", "127.0.0.1"], "gpu_args": [], "cpu_args": ["-ng"],
              "args": ["-m", str(path), "--inference-path", "/v1/audio/transcriptions", "-l", "auto", "--convert", *extra]}
    else:
        mmproj = body.get("mmproj")
        if mmproj and not (Path(mmproj).is_file() and str(mmproj).endswith(".gguf")):
            raise ValueError("mmproj: an existing .gguf file")
        m["args"] = ["-m", str(path), *(["--mmproj", str(mmproj)] if mmproj else []), "-c", str(ctx),
                     *(["--embeddings"] if kind == "embeddings" and "--embeddings" not in extra else []), *extra]
    if body.get("note"):
        m["note"] = str(body["note"])[:200]
    return m


# ---------------------------------------------------------------- model config: the knobs of a llama-server model
# name -> (flags it is written as, first is used; kind). Everything else in "args" is kept as is or shown as extra flags.
KNOBS = {"ctx": (["-c", "--ctx-size"], int), "parallel": (["--parallel", "-np"], int),
         "ctk": (["-ctk", "--cache-type-k"], str), "ctv": (["-ctv", "--cache-type-v"], str),
         "fa": (["-fa", "--flash-attn"], str), "threads": (["-t", "--threads"], int),
         "batch": (["-b", "--batch-size"], int), "ubatch": (["-ub", "--ubatch-size"], int)}
KV_TYPES = ("f16", "bf16", "q8_0", "q5_1", "q5_0", "q4_1", "q4_0")
FIXED = {"-m", "--model", "--mmproj", "--inference-path", "-l", "--language"}  # file and fixed-role flags: never shown as extra
LIMITS = {"ctx": (256, 4_194_304), "parallel": (1, 64), "threads": (1, 64), "batch": (32, 65536), "ubatch": (16, 65536), "ngl": (0, 999)}


def model_config(m: dict) -> dict:
    """The model's knobs as the Config panel shows them (None = the engine's default), plus its other flags."""
    import shlex
    args, cfg, fixed, extra, i = m["args"], {k: None for k in KNOBS}, [], [], 0
    flag_of = {f: k for k, (fs, _) in KNOBS.items() for f in fs}
    while i < len(args):
        a = args[i]
        if a in flag_of and i + 1 < len(args):
            cfg[flag_of[a]] = KNOBS[flag_of[a]][1](args[i + 1]); i += 2; continue
        if a in FIXED and i + 1 < len(args):
            fixed += args[i:i + 2]; i += 2; continue
        if a in ("--embeddings", "--convert"):
            fixed.append(a); i += 1; continue
        extra.append(a); i += 1
    if cfg["fa"] is None and not m.get("exe"):
        cfg["fa"] = m.get("common", COMMON)[m.get("common", COMMON).index("-fa") + 1] if "-fa" in m.get("common", COMMON) else None
    g = m.get("gpu_args", ["-ngl", "999"])
    cfg["ngl"] = int(g[g.index("-ngl") + 1]) if "-ngl" in g else None
    return {**cfg, "extra": shlex.join(extra), "fixed": fixed, "engine": "whisper" if m.get("exe") else "llama"}


def parse_config(m: dict, body) -> dict:
    """A model entry with new knobs; ValueError with the reason otherwise. Keys left out keep their value; null = default."""
    import shlex
    if not isinstance(body, dict):
        raise ValueError("body must be an object")
    cur = model_config(m)
    cfg = {k: body.get(k, cur[k]) for k in (*KNOBS, "ngl")}
    for k, (lo, hi) in LIMITS.items():
        if cfg[k] is not None:
            try:
                cfg[k] = int(cfg[k])
            except (TypeError, ValueError):
                raise ValueError(f"{k}: a whole number") from None
            if not lo <= cfg[k] <= hi:
                raise ValueError(f"{k}: {lo:,} to {hi:,}")
    for k in ("ctk", "ctv"):
        if cfg[k] is not None and cfg[k] not in KV_TYPES:
            raise ValueError(f"{k}: one of {', '.join(KV_TYPES)}")
    if cfg["fa"] is not None and cfg["fa"] not in ("on", "off", "auto"):
        raise ValueError("fa: on, off or auto")
    if (cfg["ctv"] or "f16") not in ("f16", "bf16") and cfg["fa"] == "off":
        raise ValueError("a quantized V cache needs flash attention on")
    if cfg["parallel"] and cfg["ctx"] and cfg["ctx"] // cfg["parallel"] < 256:
        raise ValueError("ctx / parallel: each slot needs at least 256 tokens")
    if cfg["batch"] and cfg["ubatch"] and cfg["ubatch"] > cfg["batch"]:
        raise ValueError("ubatch: not more than batch")
    try:
        extra = shlex.split(str(body.get("extra", cur["extra"])))
    except ValueError as e:
        raise ValueError(f"extra: {e}") from None
    banned = {"--port", "--host", *FIXED, *(f for fs, _ in KNOBS.values() for f in fs), "-ngl", "--n-gpu-layers"}
    if bad := banned & set(extra):
        raise ValueError(f"extra: set {', '.join(sorted(bad))} with the fields above, not here")
    args = list(cur["fixed"])
    if cur["engine"] == "whisper":  # whisper-server takes threads only
        args += [*(["-t", str(cfg["threads"])] if cfg["threads"] else []), *extra]
        return {**m, "args": args}
    common = m.get("common", COMMON)
    default_fa = common[common.index("-fa") + 1] if "-fa" in common else None
    for k, (flags, _) in KNOBS.items():
        if cfg[k] is not None and not (k == "fa" and cfg[k] == default_fa):
            args += [flags[0], str(cfg[k])]
    out = {**m, "args": args + extra}
    if body.get("vram_mib") is not None:  # from a benchmark: the memory it really used
        v = int(body["vram_mib"])
        if not 50 <= v <= 200_000:
            raise ValueError("vram_mib: 50 to 200,000")
        out["vram_mib"] = v
    if cfg["ngl"] is not None:
        out["gpu_args"] = ["-ngl", str(cfg["ngl"])]
    return out


# ---------------------------------------------------------------- layouts (saved combinations)
def layouts() -> list[dict]:
    if not LAYOUTS.exists():
        p = placement()
        dev = lambda mid, d: p.get(mid, {}).get("device") or d
        _save(LAYOUTS, [
            {"id": "aegis", "name": "AEGIS", "builtin": True,
             "description": "Both judges plus Strata on the 4070 Ti: 16K context, 8 slots, for many browsers.",
             "strata": {"mode": "aegis"}, "models": {"strata": "4070", "judge1": dev("judge1", "3060"), "judge2": dev("judge2", "3060")}},
            {"id": "agentic-5", "name": "Agentic: five agents", "builtin": True,
             "description": "No judges. Strata on both cards, for several agents at once.",
             "strata": {"mode": "agentic", "agentic": {"ctx": 262144, "slots": 5}}, "models": {"strata": "4070", "judge1": None, "judge2": None}},
            {"id": "agentic-1m", "name": "Agentic: big context", "builtin": True,
             "description": "No judges. One very long chat; the 3060 helps the 4070 Ti.",
             "strata": {"mode": "agentic", "agentic": {"ctx": 1048576, "slots": 1}}, "models": {"strata": "4070", "judge1": None, "judge2": None}},
        ])
    return json.loads(LAYOUTS.read_text())


def save_layouts(items: list[dict]) -> None:
    _save(LAYOUTS, items)


def edit_layout(items: list[dict], lid: str, body, lib: dict, parse_strata) -> list[dict]:
    """Change a layout: name, description, Strata's settings, where models run, port wiring, or its place (move: -1 up, +1 down).
    A model or port the new list leaves out stays as it is when the layout is applied. ValueError with the reason otherwise."""
    import re
    i = next((n for n, x in enumerate(items) if x["id"] == lid), None)
    if i is None or not isinstance(body, dict):
        raise ValueError("no such layout")
    lay = dict(items[i])
    if "name" in body:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 _.:()+-]{0,39}", str(body["name"]).strip()):
            raise ValueError("name: 1-40 letters, digits, space and _ . : ( ) + -")
        lay["name"] = str(body["name"]).strip()
    if "description" in body:
        lay["description"] = str(body["description"]).strip()[:200]
    if "strata" in body:
        lay["strata"] = parse_strata(body["strata"])
    if "models" in body:
        known = {m["id"]: m for m in lib["models"] if not m.get("locked") and m["run"] != "none"}
        if not isinstance(body["models"], dict):
            raise ValueError("models: a device or null for each model")
        for mid, dev in body["models"].items():
            if mid not in known:
                raise ValueError(f"no model {mid} that can move")
            if dev is not None and dev not in known[mid]["devices"]:
                raise ValueError(f"{known[mid]['name']} runs on: {', '.join(known[mid]['devices'])}")
        lay["models"] = body["models"]
    if "ports" in body:
        ports, ids = {str(x["port"]) for x in lib.get("ports", [])}, {m["id"] for m in lib["models"]}
        if not isinstance(body["ports"], dict) or not all(p in ports and (m is None or m in ids) for p, m in body["ports"].items()):
            raise ValueError("ports: a hub port with a library model or null")
        lay["ports"] = body["ports"]
    items = [*items[:i], lay, *items[i + 1:]]
    if body.get("move") in (-1, 1) and 0 <= i + body["move"] < len(items):
        j = i + body["move"]
        items[i], items[j] = items[j], items[i]
    return items


# ---------------------------------------------------------------- backup: everything but the API keys
BACKUP_FILES = {"library": LIBRARY, "placement": PLACEMENT, "layouts": LAYOUTS, "settings": SETTINGS}


def backup(extra: dict[str, Path]) -> dict:
    files = {**BACKUP_FILES, **extra}
    return {"local_ai_hub_backup": 1, **{k: json.loads(f.read_text()) for k, f in files.items() if f.exists()}}


def restore(body, extra: dict[str, Path]) -> list[str]:
    """Write back a backup; checks its shape first so a wrong file changes nothing. Returns the parts restored."""
    if not isinstance(body, dict) or body.get("local_ai_hub_backup") != 1:
        raise ValueError("not a Local AI Hub backup file")
    files = {**BACKUP_FILES, **extra}
    lib = body.get("library")
    if lib is not None and not (isinstance(lib, dict) and isinstance(lib.get("models"), list) and isinstance(lib.get("devices"), dict)
                                and all(isinstance(m, dict) and {"id", "name", "run"} <= m.keys() for m in lib["models"])):
        raise ValueError("library: models and devices missing")
    if body.get("layouts") is not None and not (isinstance(body["layouts"], list) and all(isinstance(x, dict) and "id" in x for x in body["layouts"])):
        raise ValueError("layouts: a list of layouts")
    if body.get("settings") is not None:
        parse_settings(body["settings"])  # same checks as the Settings page
    done = []
    for k, f in files.items():
        if body.get(k) is not None:
            _save(f, body[k])
            done.append(k)
    return done


def snapshot_layout(lib: dict, g: dict, name: str, description: str, mode: dict) -> dict:
    """The current setup as a layout: where each movable model runs (None = stopped), port wiring, Strata's settings."""
    import re
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 _.:()+-]{0,39}", name):
        raise ValueError("name: 1-40 letters, digits, space and _ . : ( ) + -")
    models = {x["id"]: x["device"] if x["up"] else None for x in status(lib, g) if not x.get("locked") and x["run"] != "none"}
    return {"id": _slug(name, {x["id"] for x in layouts()}), "name": name, "description": description[:200],
            "strata": {"mode": mode["mode"], **({"agentic": mode["agentic"]} if mode["mode"] == "agentic" else {})},
            "models": models, "ports": {str(x["port"]): x.get("model") for x in lib.get("ports", [])}}


# ---------------------------------------------------------------- live monitor
def monitor_sample(lib: dict, procs_cache: dict) -> dict:
    """One sample: per-GPU stats, nvtop's snapshot, every model's processes (CPU, RAM, GPU memory) and top's text."""
    import shutil, time
    q = "index,name,uuid,utilization.gpu,utilization.memory,temperature.gpu,power.draw,power.limit,fan.speed,clocks.sm,memory.used,memory.total"
    gpus_out = []
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
        for line in out.splitlines():
            v = [x.strip() for x in line.split(",")]
            num = lambda s: float(s) if s.replace(".", "", 1).isdigit() else None
            gpus_out.append({"index": int(v[0]), "name": v[1], "uuid": v[2], "util": num(v[3]), "mem_util": num(v[4]), "temp": num(v[5]),
                             "power": num(v[6]), "power_limit": num(v[7]), "fan": num(v[8]), "clock": num(v[9]), "mem_used": num(v[10]), "mem_total": num(v[11])})
    g = gpus()
    by_uuid = {d["uuid"]: k for k, d in lib["devices"].items() if "uuid" in d}
    procs = []
    for m in status(lib, g):
        for pid in _tree(m["pid"]) if m.get("pid") else []:
            p = procs_cache.get(pid)
            try:
                if p is None:
                    p = procs_cache[pid] = psutil.Process(pid)
                    p.cpu_percent(None)  # the first call primes the counter
                with p.oneshot():
                    procs.append({"model": m["id"], "model_name": m["name"], "pid": pid, "cmd": p.name(), "cpu": round(p.cpu_percent(None), 1),
                                  "rss": p.memory_info().rss, "threads": p.num_threads(), "status": p.status(),
                                  "gpu": {by_uuid.get(u, u): mib for u, mib in g["apps"].get(pid, [])}})
            except psutil.Error:
                procs_cache.pop(pid, None)
    alive = {x["pid"] for x in procs}
    for pid in [k for k in procs_cache if k not in alive]:
        procs_cache.pop(pid, None)
    nvtop = top = ""
    if shutil.which("nvtop"):
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            nvtop = subprocess.run(["nvtop", "-s"], capture_output=True, text=True, timeout=5).stdout
    pids = [str(x["pid"]) for x in procs][:20]  # top takes at most 20 -p pids
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        cmd = ["top", "-b", "-n", "1", "-w", "200"] + (["-p", ",".join(pids)] if pids else [])
        top = subprocess.run(cmd, capture_output=True, text=True, timeout=5, env={**os.environ, "COLUMNS": "200"}).stdout
        if not pids:
            top = "\n".join(top.splitlines()[:5]) + "\n\n(no model processes running)"
    vm = psutil.virtual_memory()
    return {"t": time.time(), "gpus": gpus_out, "procs": procs, "nvtop": nvtop, "top": top,
            "cpu": psutil.cpu_percent(None), "cpus": psutil.cpu_percent(None, percpu=True), "ram_used": vm.total - vm.available, "ram_total": vm.total,
            "load": os.getloadavg()}
