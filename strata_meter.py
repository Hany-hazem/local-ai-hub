#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["httpx>=0.27", "starlette>=0.40", "uvicorn>=0.32", "psutil>=5.9", "websockets>=13"]
# ///
"""Local AI Hub (was the Strata meter): API keys and token counts, hub ports, models per device, layouts and a live monitor.

  strata_meter.py              serve on 0.0.0.0:8181 -> Strata on 127.0.0.1:8180 (systemd --user: strata-meter.service)
  strata_meter.py add NAME     make a key for an agent and print it once
  strata_meter.py remove NAME  revoke a key (its counts stay)
  strata_meter.py usage        print the counters

Dashboard (this PC only): http://127.0.0.1:8181/meter - make and revoke keys, watch each key's tokens.
Token counts: every llama-server model in the hub library (its /metrics, every 5 s, kept in models.json).
Engine panel: Start/Stop for Strata and each watched server; Stop ends whatever listens on that port on 127.0.0.1.
AI hub (hub.py, ~/.config/ai-hub/models.json): every local model with the device it runs on; the dashboard drags
models between the 4070 Ti, the 3060 and the CPU. Strata and the hub's llama-servers start here, not from any repo.
STRATA_METER_STRATA_CONFIG=<Strata run config> adds two modes: AEGIS (the watched judges at 8 slots x 6K with q4_0 KV
— env JUDGE_CTX/JUDGE_SLOTS/JUDGE_KV for the start script — plus Strata at 16K x 8 from a copy of that config)
and Agentic (no judges; Strata with the context and slots picked on the page, from a copy of that config).

Keys: ~/.local/state/strata-meter/keys.json {"name": "sk-..."}.
Counts: usage.json next to it, written after every request, so they survive restarts.
Strata itself stays stock, on 127.0.0.1 with no key; only /health is open here without a key.
"""
import asyncio, contextlib, hmac, json, os, re, secrets, signal, socket, subprocess, sys, threading, time
from pathlib import Path

import httpx
import psutil

import uvicorn

import bench
import hub
import term


class QuietServer(uvicorn.Server):
    """An extra hub port in the main server's event loop: the main server owns the signals."""
    def capture_signals(self):
        return contextlib.nullcontext()
from starlette.applications import Starlette
from starlette.background import BackgroundTask
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
from starlette.routing import Route, WebSocketRoute

STATE = Path(os.environ.get("STRATA_METER_DIR", Path.home() / ".local/state/strata-meter"))
KEYS, USAGE, MODELS = STATE / "keys.json", STATE / "usage.json", STATE / "models.json"
REQUESTS, PRICES = STATE / "requests.jsonl", STATE / "prices.json"
BENCH_LOG = STATE / "bench.jsonl"
# What the same tokens would cost in the cloud, US$ per 1M (Qwen4-35B-A3B on Alibaba / Vercel per price aggregators, Dec 2026); the dashboard edits it.
DEFAULT_PRICES = {"input_per_m": 0.06, "output_per_m": 0.36}
UPSTREAM = os.environ.get("STRATA_UPSTREAM", "http://127.0.0.1:8180")
RENAMED = {"Judge 1 · Qwen3Guard": "judge1", "Judge 2 · Nemotron": "judge2", "LAYA · Focused CPU": "laya-cpu"}  # counters/prices kept under old names until 2026-12-14


def targets() -> dict[str, dict]:
    """Every server whose /metrics the hub reads for token counts: each llama-server model in the library and any
    with "metrics": true (LAYA), by id, on its own port. key -> {"name", "url"}."""
    return {m["id"]: {"name": m["name"], "url": f"http://127.0.0.1:{m['port']}"} for m in hub.library()["models"]
            if m.get("port") and (m.get("metrics") or (m["run"] == "llama" and not m.get("exe")))}


def migrate_names(d: dict) -> dict:
    return {RENAMED.get(k, k): v for k, v in d.items()}
STRATA_CONFIG = os.environ.get("STRATA_METER_STRATA_CONFIG", "")
MODE, AGENTIC_CONFIG, AEGIS_CONFIG = STATE / "mode.json", STATE / "strata-agentic.json", STATE / "strata-aegis.json"
# AEGIS serving profile (measured Dec 2026 load test): classification needs many small slots, not huge context.
# Judges: 8 slots x 6,144 tokens (49,152 total) with q4_0 KV — both fit the 3060 beside their weights (f16 KV at
# 32 slots would need 13.5 GiB for one judge). Strata: 16K x 8 — throughput parity with 256K x 2, while 6K x 32
# starved the expert cache (slot sessions evict it) and halved throughput; the engine caps fused batching at 8 anyway.
AEGIS_CTX, AEGIS_SLOTS = 16384, 8
AEGIS_JUDGE_CTX, AEGIS_JUDGE_SLOTS, AEGIS_JUDGE_KV = 49152, 8, "-ctk q4_0 -ctv q4_0"
CONTEXTS = [65536, 131072, 262144, 409600, 524288, 786432, 1048576]   # Qwen4-35B-A3B is natively 1,048,576 tokens
KV_BYTES_PER_TOKEN = 5_760   # q4_0 K/V of Qwen4's 10 attention layers (int8 takes 10,560, k8v4 8,160); Strata pins it for every slot plus one main session
DEFAULT_MODE = {"mode": "aegis", "agentic": {"ctx": 1048576, "slots": 1}}
PAGE = Path(__file__).with_name("meter.html")
MAIN_PORT = int(os.environ.get("STRATA_METER_PORT", "8181"))
NAME_OK = re.compile(r"[A-Za-z0-9][A-Za-z0-9 _.-]{0,39}")
HOP = {"host", "content-length", "connection", "keep-alive", "transfer-encoding", "authorization", "x-api-key"}


def _save(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    tmp.chmod(0o600)
    tmp.replace(path)


def load_keys() -> dict[str, str]:
    STATE.mkdir(parents=True, exist_ok=True)
    return json.loads(KEYS.read_text()) if KEYS.exists() else {}


def local_admin(request) -> bool:
    """The dashboard makes keys, so only this PC may use it: the connection is local, the Host is a local name
    (no DNS rebinding), and a browser Origin, if any, is this same page (no other site posting to it)."""
    host = request.headers.get("host", "").rsplit(":", 1)[0]
    origin = request.headers.get("origin")
    return (request.client is not None and request.client.host in ("127.0.0.1", "::1")
            and host in ("127.0.0.1", "localhost", "[::1]")
            and (origin is None or origin.split("://", 1)[-1] == request.headers.get("host")))


def client_env() -> dict:
    """This process's environment for programs it starts. In the login session STRATA_API_KEY is a client's key for this hub;
    Strata would read it as "require this key" and refuse the hub."""
    return {k: v for k, v in os.environ.items() if k != "STRATA_API_KEY"}


async def terminal(ws) -> None:
    """The Engine tab's terminals. They run commands as this user, so only the dashboard's own page on this PC may open one:
    unlike the rest of the dashboard, a caller that sends no Origin is refused too."""
    strata_dir = hub.settings()["strata_dir"]
    cmd = term.command(ws.path_params["kind"], strata_dir, UPSTREAM)
    if cmd is None or not ws.headers.get("origin") or not local_admin(ws):
        return await ws.close(1008)
    await term.serve(ws, cmd, strata_dir, {**client_env(), "TERM": "xterm-256color", "COLORTERM": "truecolor", "HUB_STRATA_DIR": strata_dir, "STRATA_URL": UPSTREAM})


def load_prices() -> dict:
    """{"input_per_m", "output_per_m"} for Strata, and "models": the same per watched server (0 until set)."""
    p = {**DEFAULT_PRICES, "models": {}, **(json.loads(PRICES.read_text()) if PRICES.exists() else {})}
    saved = migrate_names(p["models"])
    p["models"] = {n: {**{k: 0.0 for k in DEFAULT_PRICES}, **saved.get(n, {})} for n in targets()}
    return p


def parse_price(row) -> dict:
    """Two numbers, US$ per 1M tokens, 0 to 1000; ValueError otherwise (also for NaN and inf)."""
    try:
        out = {k: float(row[k]) for k in DEFAULT_PRICES}
    except (KeyError, TypeError):
        raise ValueError from None
    if not all(0 <= v < 1000 for v in out.values()):
        raise ValueError
    return out


PERF_READ, PERF_WRITE = 1000, 64  # shorter reads or answers say nothing about speed: start-up time dominates them
CTX_STEPS = [(32768, "Up to 32K"), (65536, "32K to 64K"), (131072, "64K to 128K"), (262144, "128K to 256K"), (1 << 60, "Over 256K")]


def speeds(rows: list[dict]) -> dict:
    """Peak and average reading and writing speed of requests logged with "perf" = [tokens read, ms, tokens written, ms, requests open].
    Averages are total tokens over total time, so one quick short request cannot lift them."""
    out = {}
    for kind, n, ms, least in (("read", 0, 1, PERF_READ), ("write", 2, 3, PERF_WRITE)):
        got = [(r["perf"][n] / r["perf"][ms] * 1000, r) for r in rows if r["perf"][n] >= least and r["perf"][ms] > 0]
        top = max(got, key=lambda x: x[0], default=None)
        out[kind] = {"count": len(got), "avg": sum(r["perf"][n] for _, r in got) / sum(r["perf"][ms] for _, r in got) * 1000 if got else None,
                     "peak": top and {"tok_s": top[0], "tokens": top[1]["perf"][n], "context": top[1]["in"], "t": top[1]["t"], "key": top[1]["key"], "open": top[1]["perf"][4]}}
    return out


def performance(since: float) -> dict:
    # shortcut: reads the whole log on each call (the open Speed tab asks every 10 s); rotate requests.jsonl when it passes ~100 MB
    lines = REQUESTS.read_text().splitlines() if REQUESTS.exists() else []
    rows = [r for r in (json.loads(x) for x in lines if '"perf"' in x) if r["t"] >= since]
    by_ctx, low = [], 0
    for high, label in CTX_STEPS:
        by_ctx.append({"label": label, **speeds([r for r in rows if low < r["in"] <= high])})
        low = high
    by_open = [{"label": f"{n} at once" if n < 5 else "5 or more", **speeds([r for r in rows if min(r["perf"][4], 5) == n])} for n in range(1, 6)]
    return {"requests": len(rows), "first": rows[0]["t"] if rows else None, "total": speeds(rows), "by_context": by_ctx, "by_open": by_open,
            "least": {"read": PERF_READ, "write": PERF_WRITE}}


def recent(n: int = 100) -> list[dict]:
    # shortcut: reads the whole log for its tail; rotate requests.jsonl when it passes ~100 MB
    if not REQUESTS.exists():
        return []
    return [json.loads(x) for x in REQUESTS.read_text().splitlines()[-n:] if x.strip()][::-1]


def lan_ip() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))  # UDP: picks the outgoing interface, sends nothing
            return s.getsockname()[0]
        except OSError:
            return "127.0.0.1"


def new_key(keys: dict[str, str], name: str) -> str:
    if not NAME_OK.fullmatch(name):
        raise ValueError("name: 1-40 letters, digits, space, _ . - (starting with a letter or digit)")
    if name in keys:
        raise ValueError(f"{name} already has a key")
    keys[name] = "sk-" + secrets.token_urlsafe(32)
    _save(KEYS, keys)
    return keys[name]


def port_of(url: str) -> int:
    return httpx.URL(url).port or 80


def stop_port(port: int) -> bool:
    """End the process listening on 127.0.0.1:port and its children; False if nothing listens."""
    pids = {c.pid for c in psutil.net_connections("tcp") if c.status == psutil.CONN_LISTEN and c.laddr.port == port and c.pid}
    procs = []
    for pid in pids - {os.getpid()}:
        with contextlib.suppress(psutil.NoSuchProcess):
            p = psutil.Process(pid)
            procs += [p, *p.children(recursive=True)]
    for p in procs:
        with contextlib.suppress(psutil.NoSuchProcess):
            p.send_signal(signal.SIGTERM)
    _, alive = psutil.wait_procs(procs, timeout=15)
    for p in alive:  # a model that ignores SIGTERM for 15 s
        with contextlib.suppress(psutil.NoSuchProcess):
            p.kill()
    return bool(procs)


# ---------------------------------------------------------------- agent catalog: what an AI agent needs to use this PC's models
def api_of(m: dict) -> dict:
    """How to call a model: its API style, endpoints and one example request body."""
    kind = m.get("kind")
    if m["id"] in ("laya",) or m.get("run") == "systemd" and kind == "decision":
        return {"style": "laya", "endpoints": ["POST /classify  {\"text\": \"...\"} (max 4,096 chars)",
                                               "POST /search  {\"title\", \"headings\", \"text\"}", "GET /metrics"],
                "headers": {"X-Laya-Local": "1"},
                "notes": "Returns {block, score, previous, input_tokens}; block=true means the text should be blocked. "
                         "Needs the header X-Laya-Local: 1 and no Origin header (refused from browsers)."}
    if kind == "embeddings":
        return {"style": "openai-embeddings", "endpoints": ["POST /v1/embeddings  {\"input\": [\"text\", ...]}", "GET /health"]}
    if kind == "voice in":
        return {"style": "openai-transcriptions", "endpoints": ["POST /v1/audio/transcriptions  multipart: file=@audio.wav, language=en|ar (optional)"],
                "notes": "Any common audio format; returns {text, language}."}
    if kind == "voice out" and m.get("socket"):
        return {"style": "kokoro-socket", "endpoints": [f"unix socket {m['socket']}"],
                "notes": "Send a 4-byte big-endian length, then JSON {text, voice (am_michael), speed (1.0), lang (en-us; Arabic text uses MMS)}. "
                         "Replies are chunks: 8 bytes big-endian (sample_rate, byte_length) then 16-bit mono PCM; (0, 0) ends. This PC only."}
    out = {"style": "openai-chat", "endpoints": ["POST /v1/chat/completions", "POST /v1/completions", "GET /v1/models", "GET /health"],
           "notes": "OpenAI-compatible: stream, temperature, max_tokens and tools work as usual."}
    if kind == "judge":
        out["notes"] = "A safety classifier. Send the text to check as the user message; it answers with its verdict as text" + (
            " ('Safety: Safe|Unsafe|Controversial' and 'Categories: ...')." if "guard" in m["name"].lower() else ".")
    return out


def catalog_md(c: dict) -> str:
    """The catalog as Markdown, for agents that read text better than JSON."""
    L = [f"# {c['name']}", "", c["about"], "", "## How to connect", ""]
    L += [f"- {x}" for x in c["how_to"]]
    L += ["", "## Ports (call these, never a model's internal port)", ""]
    for p in c["ports"]:
        m = p["model"]
        L.append(f"### {p['port']} · {p['name']}")
        L.append(f"- URL on this PC: `{p['url']}`" + (f" · from the LAN: `{p['lan_url']}`" if p.get("lan_url") else " · this PC only"))
        L.append("- API key: " + ("required (Authorization: Bearer <key>)" if p["key_on_this_pc"] else
                                  "required from the LAN (Authorization: Bearer <key>); optional on this PC" if p["needs_key"] else "not needed"))
        if m:
            ctx = f", context {m['context']:,} tokens" + (f" ({m.get('slots_detail') or format(m['context_per_slot'], ',') + ' per request'}, {m['slots']} at once)" if m.get("slots") else "") if m.get("context") else ""
            L.append(f"- Model: **{m['name']}** ({m['kind']}) · {m['status']}" + (f" on {m['device']}" if m.get("device") else "") + ctx)
            L.append(f"- API: {m['api']['style']}: " + "; ".join(f"`{e}`" for e in m["api"]["endpoints"]))
            if m["api"].get("headers"):
                L.append("- Headers: " + ", ".join(f"`{k}: {v}`" for k, v in m["api"]["headers"].items()))
            if m["api"].get("notes"):
                L.append(f"- {m['api']['notes']}")
            if p.get("example"):
                L += ["", "```bash", p["example"], "```"]
        else:
            L.append("- Nothing wired: answers 503.")
        L.append("")
    others = [m for m in c["models"] if not m["ports"]]
    if others:
        L += ["## Models without a port", ""]
        for m in others:
            L.append(f"- **{m['name']}** ({m['kind']}) · {m['status']}" + (f" on {m['device']}" if m.get("device") else "")
                     + (f" · {m['api']['style']}: {m['api']['endpoints'][0]}" if m["api"]["style"] == "kokoro-socket" else " · not reachable until a port is wired to it"))
        L.append("")
    L += ["## Devices", ""] + [f"- {d['name']}: {d['free_mib']:,} MiB free of {d['total_mib']:,}" for d in c["devices"]]
    if c.get("strata"):
        st = c["strata"]
        L += ["", "## Strata (main chat on 8181)", "", f"- Mode: {st['mode']}, context {st['context']:,} tokens per request, {st['slots']} requests at once."]
    if c.get("your_usage"):
        u = c["your_usage"]
        L += ["", f"## Your key ({c['you']})", "", f"- {u.get('requests', 0):,} requests, {u.get('input_tokens', 0):,} tokens in, {u.get('output_tokens', 0):,} out."]
    L += ["", "## Limits", ""] + [f"- {x}" for x in c["limits"]]
    return "\n".join(L) + "\n"


def parse_bench(body) -> dict:
    """A benchmark job from the page; ValueError with the reason otherwise."""
    if not isinstance(body, dict):
        raise ValueError("body must be an object")
    lib = hub.library()
    m = next((x for x in lib["models"] if x["id"] == body.get("model")), None)
    if m is None:
        raise ValueError("model: pick one")
    mode = body.get("mode", "spawn")
    if mode not in ("spawn", "live"):
        raise ValueError("mode: spawn or live")
    nums = {}
    for k, lo, hi, d in (("prompt_tokens", 16, 131072, 512), ("gen_tokens", 0, 4096, 128), ("concurrency", 1, 64, 1), ("repeats", 1, 10, 2)):
        try:
            nums[k] = int(body.get(k, d))
        except (TypeError, ValueError):
            raise ValueError(f"{k}: a whole number") from None
        if not lo <= nums[k] <= hi:
            raise ValueError(f"{k}: {lo} to {hi}")
    job = {"model": m["id"], "model_name": m["name"], "mode": mode, **nums, "variants": [], "device": None, "pause_running": bool(body.get("pause_running"))}
    if m["kind"] in ("voice in", "voice out") or m.get("exe"):
        raise ValueError("speech models cannot be benchmarked here yet")
    if mode == "live":
        return job
    if m["run"] != "llama" or m.get("locked"):
        raise ValueError("only hub-run llama-server models can be started with other settings; use 'as it runs now' for this one")
    if body.get("device") not in m["devices"]:
        raise ValueError(f"device: one of {', '.join(m['devices'])}")
    variants = body.get("variants")
    if not isinstance(variants, list) or not 1 <= len(variants) <= 24:
        raise ValueError("variants: 1 to 24 settings to try")
    for v in variants:
        if not isinstance(v, dict) or not isinstance(v.get("cfg"), dict):
            raise ValueError("variants: each has a cfg")
        hub.parse_config(m, v["cfg"])  # same checks as the Config dialog
        job["variants"].append({"label": str(v.get("label", ""))[:80] or "settings", "cfg": v["cfg"]})
    job["device"] = body["device"]
    return job


def others_ram(pid: int | None) -> int:
    """RAM in use by everything except Strata (pid and its process tree)."""
    vm, strata = psutil.virtual_memory(), 0
    if pid:
        with contextlib.suppress(psutil.NoSuchProcess):
            p = psutil.Process(pid)
            # Its pinned context is shared memory that its own RSS hardly shows, so count the system's; its file pages are free cache.
            # shortcut: /tmp files are shared memory too and land on Strata here; subtract tmpfs use if /tmp ever gets big.
            strata = vm.shared + sum(i.rss - i.shared for x in [p, *p.children(recursive=True)] for i in [x.memory_info()])
    return max(3 << 30, vm.total - vm.available - strata)


def load_mode() -> dict:
    return full_mode(json.loads(MODE.read_text()) if MODE.exists() else {})


def full_mode(saved: dict) -> dict:
    """A saved mode with every setting in it: older files and layouts have no small_ctx."""
    m = {**DEFAULT_MODE, **saved}
    return {**m, "agentic": parse_agentic(m["agentic"])}


def parse_agentic(body) -> dict:
    """small_ctx is the context of the 3060's own slots (from SPLIT_FROM slots on), never more than the 4070 Ti's."""
    ctx, slots, small = int(body.get("ctx")), int(body.get("slots")), int(body.get("small_ctx") or SMALL_CTX)
    if ctx not in CONTEXTS or small not in CONTEXTS or slots not in (1, 2, 3, 4, 5, 6):
        raise ValueError(f"Strata: contexts one of {CONTEXTS}, slots 1-6")
    return {"ctx": ctx, "slots": slots, "small_ctx": min(small, ctx)}


def parse_strata(body) -> dict:
    """A layout's Strata part, checked; ValueError otherwise."""
    if not isinstance(body, dict) or body.get("mode") not in ("aegis", "agentic"):
        raise ValueError("Strata: mode aegis or agentic")
    if body["mode"] == "aegis":
        return {"mode": "aegis"}
    if not isinstance(body.get("agentic"), dict):
        raise ValueError("Strata: agentic needs ctx and slots")
    try:
        return {"mode": "agentic", "agentic": parse_agentic(body["agentic"])}
    except TypeError:
        raise ValueError("Strata: ctx and slots are numbers") from None


# Agentic mode has the RTX 3060 free (no judges): it becomes a helper expert cache (docs/SECOND_GPU.md), not a layer split.
# The 4070 Ti keeps the dense layers, the KV and reads every prompt; the 3060 holds ~6,000 more experts and hands them to
# the 4070 Ti while answering, and --resident-experts leaves those out of RAM: 1M x 1 took 24 GB of RAM instead of ~42 (measured).
# No --remote-expert-opt: on 0.1.76 it garbles output (broken tool calls, dropped words) and gains no speed (2026-12-08).
HELPER_ARGS = ["--expert-cache-device1", "auto", "--resident-experts"]
# Agentic context memory: q4_0 takes 45% less RAM than int8, and idle chats are capped at 4 GiB of RAM (Strata's own default let
# them reach 10.6 GiB). k8v4 at 512K x 5 left too little RAM to cache the 19.6 GB model file: after ~20 minutes of use Strata
# re-read it from disk at ~500 MB/s and fell to ~20 tok/s (2026-12-20).
AGENTIC_OPTS = {"--kv": "q4_0", "--conversation-cache-mib": "4096"}
HELPER_ENV = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "0,1"}   # CUDA0 = 4070 Ti, CUDA1 = 3060; "gpu" stays 0 so no layer split


# From this many slots on, each GPU answers requests of its own (strata_split.py) instead of the 3060 only helping: one copy of the
# experts in RAM, 2 slots on the 3060 (subagents; SMALL_CTX unless set), the rest at full context on the 4070 Ti. Longer prompts always go to the 4070 Ti.
SPLIT_FROM, SMALL_SLOTS, SMALL_CTX = 4, 2, 131072


def split_slots(slots: int) -> bool:
    return slots >= SPLIT_FROM


def context_bytes(ctx: int, slots: int, small_ctx: int = SMALL_CTX) -> int:
    """RAM the contexts pin: one per slot plus one for each engine."""
    if split_slots(slots):
        return KV_BYTES_PER_TOKEN * (ctx * (slots - SMALL_SLOTS + 1) + small_ctx * (SMALL_SLOTS + 1))
    return KV_BYTES_PER_TOKEN * ctx * (slots + 1)


def write_agentic_config(ctx: int, slots: int = 1, small_ctx: int = SMALL_CTX) -> None:
    """The AEGIS Strata config with another --max-context, the 3060 as helper cache or second engine, and its own engine log."""
    split = split_slots(slots)
    c = json.loads(Path(STRATA_CONFIG).read_text())
    for k in ("args", "args_written"):
        a = list(c[k])
        for flag, v in {"--max-context": str(ctx), **AGENTIC_OPTS, **({"--conversation-cache-mib": "2048"} if split else {})}.items():
            if flag in a:
                a[a.index(flag) + 1] = v
            else:
                a += [flag, v]
        c[k] = a + (HELPER_ARGS if "--expert-cache-device1" not in a and not split else [])
    if split:
        c["env"] = {**(c.get("env") or {}), "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
        c["gpu"], c["replica_shared_arena"] = [0, 1], True
        # What one running request on a card counts for, in tokens to read. Strata's 3000 kept nearly everything on the 4070; two requests
        # there write at half speed each. Replaying two days of requests, 30000 sent 3x as many to the 3060 and shortened waits.
        c["replica_load_tokens"] = 30000
        c["replicas"] = [{"gpus": [0], "args": ["--batch", str(slots - SMALL_SLOTS), "--conversation-cache-mib", "4096"]},  # 2048 held one long chat: ~119 GB/h of SSD writes
                         {"gpus": [1], "args": ["--batch", str(SMALL_SLOTS), "--max-context", str(small_ctx)]}]
    else:
        c["env"] = {**(c.get("env") or {}), **HELPER_ENV}
    c["log"] = str(Path(c["log"]).with_name(f"agentic-{ctx // 1024}k.engine.log"))
    _save(AGENTIC_CONFIG, c)


def write_aegis_config() -> None:
    """The AEGIS Strata config with the serving profile's context (16K). No helper args: the judges keep the 3060."""
    c = json.loads(Path(STRATA_CONFIG).read_text())
    for k in ("args", "args_written"):
        a = list(c[k]); a[a.index("--max-context") + 1] = str(AEGIS_CTX); c[k] = a
    c["log"] = str(Path(c["log"]).with_name(f"aegis-{AEGIS_CTX // 1024}k.engine.log"))
    _save(AEGIS_CONFIG, c)


def prom(text: str) -> dict[str, float]:
    """llama-server's /metrics: {"prompt_tokens_total": 525.0, ...} (Prometheus text, llamacpp: prefix dropped)."""
    out = {}
    for line in text.splitlines():
        if line.startswith("llamacpp:"):
            k, _, v = line[9:].partition(" ")
            with contextlib.suppress(ValueError):
                out[k] = float(v)
    return out


def fold(row: dict, raw_in: int, raw_out: int, now: float) -> None:
    """Adds what a server's counters grew by since the last look; counters that went down mean it restarted."""
    d_in = raw_in - row.get("raw_in", 0) if raw_in >= row.get("raw_in", 0) else raw_in
    d_out = raw_out - row.get("raw_out", 0) if raw_out >= row.get("raw_out", 0) else raw_out
    row["input_tokens"] = row.get("input_tokens", 0) + d_in
    row["output_tokens"] = row.get("output_tokens", 0) + d_out
    row["raw_in"], row["raw_out"] = raw_in, raw_out
    if d_in or d_out:
        row["last_used"] = now


def who(headers, keys: dict[str, str]) -> str | None:
    given = headers.get("x-api-key") or headers.get("authorization", "").removeprefix("Bearer ").strip()
    hit = None
    for name, key in keys.items():  # compare every key, whatever matches (no timing hint)
        if hmac.compare_digest(given.encode(), key.encode()) and hit is None:
            hit = name
    return hit if given else None


def usage_of(obj, seen: list[int]) -> None:
    """Folds every "usage" in a response (or one SSE event) into seen = [input, output], keeping the largest:
    OpenAI streams repeat it, Anthropic splits it over message_start/message_delta with cache fields apart."""
    if isinstance(obj, dict):
        u = obj.get("usage")
        if isinstance(u, dict):
            inp = u.get("prompt_tokens")
            if inp is None:
                inp = sum(u.get(k) or 0 for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
            out = u.get("completion_tokens", u.get("output_tokens")) or 0
            seen[0], seen[1] = max(seen[0], inp or 0), max(seen[1], out)
        if len(seen) > 2 and isinstance(obj.get("timings"), dict):
            seen[2] = obj["timings"]
        if "tokens_predicted" in obj:  # llama.cpp's /completion
            seen[0], seen[1] = max(seen[0], obj.get("tokens_evaluated") or 0), max(seen[1], obj["tokens_predicted"] or 0)
        for v in obj.values():
            if isinstance(v, dict):
                usage_of(v, seen)


def scan(chunk: bytes, buf: bytearray, seen: list[int]) -> None:
    """SSE: parse each complete `data:` line; a plain JSON body is parsed once at the end (see count)."""
    buf += chunk
    *lines, rest = bytes(buf).split(b"\n")
    buf[:] = rest
    for line in lines:
        if line.startswith(b"data:") and any(k in line for k in (b'"usage"', b'"timings"', b'"tokens_predicted"')):  # not every token's line
            try:
                usage_of(json.loads(line[5:]), seen)
            except ValueError:
                pass


class Meter:
    def __init__(self) -> None:
        self.keys = load_keys()
        self.usage = json.loads(USAGE.read_text()) if USAGE.exists() else {}
        self.lock = asyncio.Lock()
        self.move_lock, self.moving = threading.Lock(), {}  # model id -> device, while place() runs
        self.http = httpx.AsyncClient(base_url=UPSTREAM, timeout=None)
        self.models = migrate_names(json.loads(MODELS.read_text())) if MODELS.exists() else {}
        self.live = {}  # name -> {"up": bool, "active": int}, not saved
        self.strata_open = set()  # requests Strata is working on now (it has no llama-server style counter)
        self.starting = {}  # port -> Popen of the start script, while it runs
        self.servers = {}  # hub port -> (uvicorn server, task, host), all but the main one
        self.bench = {"state": "idle", "results": [], "log": [], "job": None, "current": None}
        self.bench_cancel = None
        self.alerts = []  # crash alerts the page shows: {"t", "id", "name", "why", "restarted"}
        self.port_errors = {}  # hub port -> why it could not listen

    async def watch(self) -> None:
        while True:
            for name, t in targets().items():
                url = t["url"]
                try:
                    m = prom((await self.http.get(f"{url}/metrics", timeout=2)).raise_for_status().text)
                except httpx.HTTPError:
                    self.live[name] = {"up": False, "active": 0}
                    continue
                self.live[name] = {"up": True, "active": int(m.get("requests_processing", 0))}
                row = self.models.setdefault(name, {})
                if "classifications_total" in m:  # LAYA counts decisions, not generated tokens
                    raw = int(m.get("classifications_total", 0))
                    prior = row.get("raw_count", 0)
                    row["classifications"] = row.get("classifications", 0) + (raw - prior if raw >= prior else raw)
                    row["raw_count"] = raw
                fold(row, int(m.get("prompt_tokens_total", 0) + m.get("prompt_tokens_cached_total", 0)),
                     int(m.get("tokens_predicted_total", 0)), time.time())
            _save(MODELS, self.models)
            await asyncio.sleep(5)

    async def catalog(self, you: str | None) -> dict:
        """Everything an agent needs: ports, what answers on each, how to call it, live status, devices. Built from live data."""
        lib, g = hub.library(), await asyncio.to_thread(hub.gpus)
        st = {x["id"]: x for x in await asyncio.to_thread(hub.status, lib, g)}
        mode, ip = load_mode(), lan_ip()
        devname = {k: d["name"] for k, d in lib["devices"].items()}

        def model_info(m):
            x = st.get(m["id"], {})
            info = {"id": m["id"], "name": m["name"], "kind": m["kind"], "status": "running" if x.get("up") else "starting" if m.get("port") in self.starting else "stopped",
                    "device": devname.get(x.get("device")) if x.get("up") else None, "can_run_on": [devname[d] for d in m.get("devices", []) if d in devname],
                    "api": api_of(m), "ports": [p["port"] for p in lib.get("ports", []) if p.get("model") == m["id"]]}
            if m["run"] == "llama" and not m.get("exe"):
                c = hub.model_config(m)
                if c["ctx"]:
                    info |= {"context": c["ctx"], "slots": c["parallel"] or 1, "context_per_slot": c["ctx"] // (c["parallel"] or 1)}
            elif m["run"] == "systemd" and m.get("unit"):  # a llama-server unit: its context is in the unit's command line
                cmd = subprocess.run(["systemctl", "--user", "show", m["unit"], "-p", "ExecStart", "--value"], capture_output=True, text=True).stdout.split()
                val = lambda *fl: next((int(cmd[i + 1]) for i, a in enumerate(cmd[:-1]) if a in fl and cmd[i + 1].isdigit()), None)
                if (ctx := val("-c", "--ctx-size")):
                    slots = val("-np", "--parallel") or 1
                    info |= {"context": ctx, "slots": slots, "context_per_slot": ctx // slots}
            elif m["id"] == "strata":
                ctx, slots = (mode["agentic"]["ctx"], mode["agentic"]["slots"]) if mode["mode"] == "agentic" else (16384, AEGIS_SLOTS)
                info |= {"context": ctx * slots, "slots": slots, "context_per_slot": ctx}
                if mode["mode"] == "agentic" and split_slots(slots):
                    small = mode["agentic"]["small_ctx"]
                    info |= {"context": ctx * (slots - SMALL_SLOTS) + small * SMALL_SLOTS,
                             "slots_detail": f"{slots - SMALL_SLOTS} of {ctx:,} tokens, {SMALL_SLOTS} of {small:,}; each request is sent where it fits"}
            return info

        models = {m["id"]: model_info(m) for m in lib["models"]}
        ports = []
        for p in lib.get("ports", []):
            m = models.get(p.get("model"))
            url = f"http://127.0.0.1:{p['port']}"
            row = {"port": p["port"], "name": p["name"], "url": url, "lan_url": f"http://{ip}:{p['port']}" if p.get("host") == "0.0.0.0" else None,
                   "needs_key": bool(p.get("key") or p.get("main")), "key_on_this_pc": bool(p.get("main")), "model": m}
            if m:
                auth = ' -H "Authorization: Bearer $KEY"' if row["needs_key"] else ""
                ex = {"openai-chat": f"curl {url}/v1/chat/completions{auth} -H 'Content-Type: application/json' -d '{{\"messages\":[{{\"role\":\"user\",\"content\":\"Hello\"}}]}}'",
                      "openai-embeddings": f"curl {url}/v1/embeddings{auth} -H 'Content-Type: application/json' -d '{{\"input\":[\"hello\"]}}'",
                      "openai-transcriptions": f"curl {url}/v1/audio/transcriptions{auth} -F file=@audio.wav",
                      "laya": f"curl {url}/classify -H 'X-Laya-Local: 1' -H 'Content-Type: application/json' -d '{{\"text\":\"text to check\"}}'"}
                row["example"] = ex.get(m["api"]["style"])
            ports.append(row)
        devices = [{"id": k, "name": d["name"], **({"total_mib": g["cards"][d["uuid"]]["total"], "free_mib": g["cards"][d["uuid"]]["total"] - g["cards"][d["uuid"]]["used"]}
                    if d.get("uuid") in g["cards"] else {"total_mib": psutil.virtual_memory().total >> 20, "free_mib": psutil.virtual_memory().available >> 20})}
                   for k, d in lib["devices"].items()]
        return {"name": "Local AI Hub", "version": 1,
                "about": "One hub for every local model on this PC. Each task has a fixed port; the owner decides in the dashboard which model and device answer on it, so agents keep the same address when models change.",
                "how_to": [f"Main chat (OpenAI-compatible): base URL http://{ip}:{MAIN_PORT}/v1 from the LAN, http://127.0.0.1:{MAIN_PORT}/v1 on this PC, with your API key.",
                           "Other ports: see each port below. Ports marked 'this PC only' cannot be reached from another machine.",
                           "Status 'stopped' means the model is not loaded: requests to its port fail until the owner starts it.",
                           f"Refresh this catalog any time: GET http://{ip}:{MAIN_PORT}/v1/hub (JSON) or /v1/hub.md (this text). Same key."],
                "ports": ports, "models": list(models.values()), "devices": devices,
                "strata": {"mode": mode["mode"], **({"context": models["strata"]["context_per_slot"], "slots": models["strata"]["slots"]} if "strata" in models and models["strata"].get("slots") else {})},
                "limits": ["Agents can read this catalog and call the ports. Starting, stopping or moving models, ports, layouts and keys are changed only in the dashboard on this PC.",
                           "Long prompts: stay under each model's context per request.",
                           "Ask the owner for a key; keys are per agent and every token is counted."],
                "you": you, "your_usage": self.usage.get(you) if you else None}

    async def guard(self) -> None:
        """Crash watch: a model that should run (placed on a device) and was answering, then stopped without the hub
        stopping it, gets an alert (page + desktop notification) and, if Settings say so, a restart."""
        seen_up, restarts, missed = set(), {}, {}
        while True:
            await asyncio.sleep(10)
            try:
                lib = hub.library()
                rows = await asyncio.to_thread(hub.status, lib, await asyncio.to_thread(hub.gpus))
                conf = hub.settings()
                for x in rows:
                    if x["run"] not in ("llama", "strata", "external"):
                        continue
                    if x["up"]:
                        seen_up.add(x["id"]); missed.pop(x["id"], None)
                        continue
                    starting = x.get("port") in self.starting and self.starting[x["port"]].poll() is None
                    benching = self.bench["state"] == "running" and (self.bench["job"] or {}).get("model") == x["id"]
                    if not x["want"] or starting or benching or x["id"] not in seen_up:
                        seen_up.discard(x["id"]) if not x["want"] else None
                        continue
                    missed[x["id"]] = missed.get(x["id"], 0) + 1
                    if missed[x["id"]] < 2:  # down for two checks in a row: not a stop-then-start the hub is doing
                        continue
                    seen_up.discard(x["id"]); missed.pop(x["id"], None)
                    m = next(m for m in lib["models"] if m["id"] == x["id"])
                    why = await asyncio.to_thread(hub.why_failed, m, STATE)
                    recent = [t for t in restarts.get(x["id"], []) if time.time() - t < 600]
                    again = conf["auto_restart"] and len(recent) < 3
                    self.alerts.append({"t": time.time(), "id": x["id"], "name": x["name"], "why": why, "restarted": again})
                    del self.alerts[:-20]
                    if conf["crash_alerts"]:
                        subprocess.run(["notify-send", "-u", "critical", "-a", "Local AI Hub", f"{x['name']} stopped",
                                        why + ("\nRestarting it." if again else "")], check=False)
                    if again:
                        restarts[x["id"]] = [*recent, time.time()]
                        await asyncio.to_thread(self.place, x["id"], x["want"])
            except Exception as e:  # the watch must outlive any one bad sample
                print("guard:", e, file=sys.stderr)

    def start(self, port: int) -> None:
        """Start one model by port: Strata with the current mode's config, a hub llama model on its chosen device,
        LAYA's CPU meter with its own script."""
        if port in self.starting and self.starting[port].poll() is None:
            return
        lib = hub.library()
        port = self.model_port(port)
        if port in self.starting and self.starting[port].poll() is None:
            return
        if hub.listener(port):  # already running: a second copy would only fail on the port and overwrite its log
            return
        m = next((x for x in lib["models"] if x.get("port") == port and x["run"] == "llama"), None)
        if m is not None:
            device = hub.placement().get(m["id"], {}).get("device") or m["devices"][0]
            hub.set_want(m["id"], device)
            self.starting[port] = hub.start_llama(lib, m, device, STATE)
            return
        cmd, cwd = [os.environ.get("STRATA_LAYA_START", ""), str(port)], None
        if port == port_of(UPSTREAM) and STRATA_CONFIG:
            hub.set_want("strata", hub.placement().get("strata", {}).get("device") or "4070")   # a stop cleared it: start again after a reboot
            mode = load_mode()
            if mode["mode"] == "agentic":
                write_agentic_config(**mode["agentic"])
                cfg, slots = AGENTIC_CONFIG, mode["agentic"]["slots"]
            else:
                write_aegis_config()
                cfg, slots = AEGIS_CONFIG, AEGIS_SLOTS
            split = mode["mode"] == "agentic" and split_slots(slots)
            cmd = [".venv/bin/python", *([str(Path(__file__).with_name("strata_split.py"))] if split else ["-m", "serve.server"]),
                   "--engine", "strata", "--config", str(cfg), "--host", "127.0.0.1", "--port", str(port),
                   *([] if split else ["--parallel", str(slots)])]  # split: the config gives each engine its slots
            cwd = hub.settings()["strata_dir"]
        elif port != 8184 or not cmd[0]:
            return
        with (STATE / f"start-{port}.log").open("w") as f:
            self.starting[port] = subprocess.Popen(cmd, cwd=cwd, env=client_env(), stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT,
                                                   start_new_session=True)

    def apply_layout(self, lay: dict) -> list[dict]:
        """Put every model where the layout says (None = stopped), set Strata's mode and wire the ports.
        Stops first so the memory is free before anything starts. Blocking: call in a thread."""
        lib, results = hub.library(), []
        now = {x["id"]: x for x in hub.status(lib, hub.gpus())}
        want = {k: v for k, v in lay.get("models", {}).items() if k in now and not now[k].get("locked") and now[k]["run"] != "none"}
        if lay.get("strata"):
            old, new = load_mode(), full_mode({**load_mode(), **lay["strata"]})
            if (old["mode"], old["agentic"]) != (new["mode"], new["agentic"]) and now.get("strata", {}).get("up"):
                self.stop_model(port_of(UPSTREAM))
                now["strata"]["up"] = False
            _save(MODE, new)
        for mid, dev in want.items():  # 1. stop what moves or goes
            if now[mid]["up"] and now[mid]["device"] != dev:
                results.append({"id": mid, "action": "stopped", **dict(zip(("code", "out"), self.place(mid, None)))})
        for mid, dev in want.items():  # 2. start what should run
            if dev is not None and not (now[mid]["up"] and now[mid]["device"] == dev):
                code, out = self.place(mid, dev)
                results.append({"id": mid, "action": f"on {dev}", "code": code, "out": out})
        if lay.get("ports"):
            lib = hub.library()
            ids = {m["id"] for m in lib["models"]}
            for x in lib.get("ports", []):
                if str(x["port"]) in lay["ports"] and (lay["ports"][str(x["port"])] in ids or lay["ports"][str(x["port"])] is None):
                    x["model"] = lay["ports"][str(x["port"])]
            hub.save_library(lib)
        return results

    def autostart(self) -> None:
        """When the hub starts (boot): start every hub-run model that was left running, on its device."""
        lib, g = hub.library(), hub.gpus()
        up = {x["id"]: x["up"] for x in hub.status(lib, g)}
        for mid, want in hub.placement().items():
            m = next((x for x in lib["models"] if x["id"] == mid), None)
            if m and want.get("on") and want.get("device") and m["run"] in ("llama", "strata") and not up.get(mid):
                self.place(mid, want["device"])

    @staticmethod
    def model_port(port: int) -> int:
        """A hub port's wired model's own port; any other port as it is."""
        m = hub.wired(hub.library(), port)
        return m["port"] if m and m.get("port") else port

    def stop_model(self, port: int) -> bool:
        port = self.model_port(port)
        self.starting.pop(port, None)
        m = next((x for x in hub.library()["models"] if x.get("port") == port), None)
        if m is not None and m["run"] in ("llama", "strata"):
            hub.set_want(m["id"], None)
        return stop_port(port)

    def place(self, model_id: str, device: str | None) -> tuple[int, dict]:
        """Run a library model on a device (None = stop it). Blocking: call in a thread."""
        lib, g = hub.library(), hub.gpus()
        m = next((x for x in lib["models"] if x["id"] == model_id), None)
        if m is None:
            return 404, {"error": f"no model {model_id}"}
        if m.get("locked") or m["run"] == "none":
            return 400, {"error": f"{m['name']} is " + ("managed by other work" if m.get("locked") else "not runnable yet")}
        if device is not None and device not in m["devices"]:
            hint = " Agentic mode uses the 3060 too." if m["id"] == "strata" else ""
            return 400, {"error": f"{m['name']} runs on: {', '.join(m['devices'])}.{hint}"}
        with self.move_lock:  # several moves run at once; each model moves once at a time, and loading ones keep their room
            if model_id in self.moving:
                return 409, {"error": f"{m['name']} is already moving"}
            st = hub.status(lib, g)
            now = next(x for x in st if x["id"] == model_id)
            if device is not None and now["up"] and now["device"] == device:
                return 200, {"ok": True}
            if device is not None:
                loading = lambda x: x["id"] in self.moving or (x.get("port") in self.starting and self.starting[x["port"]].poll() is None)
                reserved = sum(max(0, x["vram_mib"] - (x.get("use") or {}).get(device, 0)) for x in st
                               if x["id"] != model_id and loading(x) and self.moving.get(x["id"], x.get("want")) == device)
                if why := hub.fits(lib, g, m, device, reserved):
                    return 409, {"error": f"{m['name']} does not fit the {lib['devices'][device]['name']}: {why}"}
            self.moving[model_id] = device
        try:
            return self._place(m, device)
        finally:
            with self.move_lock:
                self.moving.pop(model_id, None)

    def _place(self, m: dict, device: str | None) -> tuple[int, dict]:
        lib = hub.library()
        if m["run"] == "systemd":
            if device is None:
                subprocess.run(["systemctl", "--user", "stop", m["unit"]])
            else:
                hub.write_gpu_dropin(m["unit"], lib["devices"][device].get("uuid", ""))
                subprocess.run(["systemctl", "--user", "restart", m["unit"]])
        else:
            self.starting.pop(m["port"], None)
            stop_port(m["port"])
            hub.set_want(m["id"], device)
            if device is not None:
                self.start(m["port"])
        hub.set_want(m["id"], device)
        return 200, {"ok": True}

    async def switch(self, new: dict) -> None:
        """Change mode: restart Strata if its settings change; Agentic stops the judges, AEGIS starts them."""
        old, strata = load_mode(), port_of(UPSTREAM)
        judges = [m["port"] for m in hub.library()["models"] if m["kind"] == "judge" and m["run"] == "llama"]
        restart = old["mode"] != new["mode"] or (new["mode"] == "agentic" and old["agentic"] != new["agentic"])
        _save(MODE, new)
        if restart:
            self.starting.pop(strata, None)
            await asyncio.to_thread(stop_port, strata)
        for port in judges:
            if new["mode"] == "agentic":
                await asyncio.to_thread(self.stop_model, port)
            else:
                self.start(port)
        self.start(strata)

    async def add(self, name: str, seen: list, opened: int = 0) -> None:
        async with self.lock:
            row = self.usage.setdefault(name, {"requests": 0, "input_tokens": 0, "output_tokens": 0})
            row["requests"] += 1
            row["input_tokens"] += seen[0]
            row["output_tokens"] += seen[1]
            row["last_used"] = time.time()
            _save(USAGE, self.usage)
            with REQUESTS.open("a") as f:  # one line per request: the dashboard prices each one
                line = {"t": round(row["last_used"], 1), "key": name, "in": seen[0], "out": seen[1]}
                if opened and len(seen) > 2 and seen[2]:  # Strata's own timings (OpenAI-style replies only), see speeds()
                    line["perf"] = [seen[2].get(k) or 0 for k in ("prompt_n", "prompt_ms", "predicted_n", "predicted_ms")] + [opened]
                f.write(json.dumps(line) + "\n")

    async def admin(self, request):
        if not local_admin(request):
            return JSONResponse({"error": "the dashboard is for this PC only"}, 403)
        path, self.keys = request.url.path, load_keys()
        if path == "/meter":
            return HTMLResponse(PAGE.read_text(), headers={"Cache-Control": "no-store"})
        if path in ("/meter/vendor/xterm.js", "/meter/vendor/xterm.css", "/meter/vendor/addon-fit.js"):
            return FileResponse(PAGE.with_name("vendor") / path.rsplit("/", 1)[1])
        if path == "/meter/api/state" and request.method == "GET":
            try:
                up = (await self.http.get("/health", timeout=2)).status_code == 200
            except httpx.HTTPError:
                up = False
            for port, proc in list(self.starting.items()):
                if proc.poll() is not None:
                    del self.starting[port]
            names = list(self.keys) + [n for n in self.usage if n not in self.keys]
            lib_now = hub.library()
            live_hub = {x["id"]: x for x in await asyncio.to_thread(hub.status, lib_now, await asyncio.to_thread(hub.gpus))}
            models = [{"key": n, "name": t["name"], "url": t["url"], "port": port_of(t["url"]), "starting": port_of(t["url"]) in self.starting and not self.live.get(n, {}).get("up"), **self.live.get(n, {"up": False, "active": 0}),
                       "input_tokens": self.models.get(n, {}).get("input_tokens", 0),
                       "output_tokens": self.models.get(n, {}).get("output_tokens", 0),
                       "classifications": self.models.get(n, {}).get("classifications"),
                       **{k: live_hub.get(n, {}).get(k) for k in ("device", "use", "kind")}, "proc_up": live_hub.get(n, {}).get("up", False),
                       "last_used": self.models.get(n, {}).get("last_used")} for n, t in targets().items()]
            # Overview: every library model, running ones first. Strata's tokens are the sum over all keys; models
            # without a token meter (Whisper, Kokoro, ...) show their state and device only.
            by_key, overview = {m["key"]: m for m in models}, []
            for x in lib_now["models"]:
                h = live_hub.get(x["id"], {})
                row = by_key.get(x["id"]) or {"key": x["id"], "name": x["name"], "port": x.get("port"), "up": h.get("up", False), "active": 0,
                       "input_tokens": None, "output_tokens": None, "classifications": None, "last_used": None,
                       **{k: h.get(k) for k in ("device", "use", "kind")}, "proc_up": h.get("up", False)}
                if x["id"] == "strata":
                    used = list(self.usage.values())
                    row.update(up=up, active=len(self.strata_open), proc_up=bool(h.get("pid")) or up, starting=port_of(UPSTREAM) in self.starting,
                               input_tokens=sum(u.get("input_tokens", 0) for u in used), output_tokens=sum(u.get("output_tokens", 0) for u in used),
                               last_used=max((u["last_used"] for u in used if u.get("last_used")), default=None))
                overview.append(row)
            overview.sort(key=lambda r: not (r["up"] or r["proc_up"]))
            return JSONResponse({"strata_up": up, "strata_port": port_of(UPSTREAM), "strata_starting": port_of(UPSTREAM) in self.starting,
                                 "control": True, "modes": bool(STRATA_CONFIG), "mode": load_mode(), "contexts": CONTEXTS,
                                 "kv_bytes_per_token": KV_BYTES_PER_TOKEN, "split": {"from": SPLIT_FROM, "slots": SMALL_SLOTS, "ctx": SMALL_CTX}, "ram_free": psutil.virtual_memory().available,
                                 "ram_total": psutil.virtual_memory().total, "ram_others": others_ram(live_hub.get("strata", {}).get("pid")), "models": models, "overview": overview, "prices": load_prices(), "recent": recent(), "lan_url": f"http://{lan_ip()}:{request.url.port or 8181}", "keys": [
                {"name": n, "active": n in self.keys, "hint": self.keys[n][:7] + "…" if n in self.keys else None,
                 **{"requests": 0, "input_tokens": 0, "output_tokens": 0, "last_used": None}, **self.usage.get(n, {})}
                for n in names]})
        if path == "/meter/api/hub" and request.method == "GET":
            lib, g = await asyncio.to_thread(hub.library), await asyncio.to_thread(hub.gpus)
            models = await asyncio.to_thread(hub.status, lib, g)
            for x in models:
                x["starting"] = bool(x.get("port") in self.starting and not x["up"])
                if x["want"] and not x["up"] and not x["starting"] and x["run"] in ("llama", "strata"):
                    x["failed"] = await asyncio.to_thread(hub.why_failed, next(m for m in lib["models"] if m["id"] == x["id"]), STATE)
            devices = [{"id": k, "name": d["name"], **(g["cards"].get(d.get("uuid"), {}) if "uuid" in d else
                        {"total": psutil.virtual_memory().total >> 20, "used": (psutil.virtual_memory().total - psutil.virtual_memory().available) >> 20})}
                       for k, d in lib["devices"].items()]
            ports = [{**x, "listening": x["port"] in self.servers or x.get("main", False), "error": self.port_errors.get(x["port"])}
                     for x in lib.get("ports", [])]
            return JSONResponse({"devices": devices, "models": models, "ports": ports, "mode": load_mode()["mode"]})
        if path.startswith("/meter/api/hub/ports") and request.method in ("POST", "DELETE"):
            lib, tail = hub.library(), path.removeprefix("/meter/api/hub/ports").strip("/")
            try:
                port = int(tail) if tail else None
                if request.method == "DELETE":
                    row = next(x for x in lib["ports"] if x["port"] == port)
                    if row.get("main"):
                        raise ValueError("8181 is the hub itself")
                    lib["ports"].remove(row)
                else:
                    if port is not None and not any(x["port"] == port for x in lib["ports"]):
                        raise ValueError(f"no hub port {port}")
                    row = hub.parse_port(lib, await request.json(), port)
                    lib["ports"] = [row if x["port"] == row["port"] else x for x in lib["ports"]] if port else [*lib["ports"], row]
            except StopIteration:
                return JSONResponse({"error": f"no hub port {tail}"}, 404)
            except ValueError as e:
                return JSONResponse({"error": str(e)}, 400)
            hub.save_library(lib)
            await self.sync_ports()
            return JSONResponse({"ok": True, "error": self.port_errors.get(port or row["port"])})
        if path == "/meter/api/hub/place" and request.method == "POST":
            try:
                body = await request.json()
                model_id, device = str(body["id"]), body.get("device")
                if device is not None and not isinstance(device, str):
                    raise ValueError
            except (ValueError, KeyError, TypeError, AttributeError):
                return JSONResponse({"error": 'body: {"id": model, "device": "4070" | "3060" | "cpu" | null}'}, 400)
            code, out = await asyncio.to_thread(self.place, model_id, device)
            return JSONResponse(out, code)
        if path == "/meter/api/settings":
            if request.method == "POST":
                try:
                    hub.save_settings(hub.parse_settings(await request.json()))
                except (ValueError, TypeError) as e:
                    return JSONResponse({"error": str(e)}, 400)
            return JSONResponse({**hub.settings(), "check": await asyncio.to_thread(hub.check_settings, hub.settings())})
        if path == "/meter/api/hub/scan" and request.method == "GET":
            return JSONResponse({"files": await asyncio.to_thread(hub.scan, hub.settings()["folders"])})
        if path == "/meter/api/hub/models" and request.method == "POST":
            lib = hub.library()
            try:
                body = await request.json()
                m = hub.parse_new_model(lib, body)
                row = hub.parse_port(lib, {"port": body["hub_port"], "name": m["name"]}) if body.get("hub_port") else None
            except ValueError as e:
                return JSONResponse({"error": str(e)}, 400)
            lib["models"].append(m)
            if row:
                row["model"] = m["id"]  # parse_port checked the id before the model existed
                lib["ports"].append(row)
            hub.save_library(lib)
            if row:
                await self.sync_ports()
            return JSONResponse(m)
        if re.fullmatch(r"/meter/api/hub/models/[\w-]+/log", path) and request.method == "GET":
            m = next((x for x in hub.library()["models"] if x["id"] == path.split("/")[-2]), None)
            if m is None:
                return JSONResponse({"error": "no such model"}, 404)
            return JSONResponse({"log": await asyncio.to_thread(hub.log_tail, m, STATE)})
        if re.fullmatch(r"/meter/api/hub/models/[\w-]+/config", path):
            lib, mid = hub.library(), path.split("/")[-2]
            m = next((x for x in lib["models"] if x["id"] == mid), None)
            if m is None or m["run"] != "llama" or m.get("locked"):
                return JSONResponse({"error": "only models the hub runs with llama-server or whisper-server have a config here"}, 400)
            if request.method == "POST":
                try:
                    new = hub.parse_config(m, await request.json())
                except (ValueError, json.JSONDecodeError) as e:
                    return JSONResponse({"error": str(e)}, 400)
                lib["models"][lib["models"].index(m)] = m = new
                hub.save_library(lib)
            st = next(x for x in await asyncio.to_thread(hub.status, lib, await asyncio.to_thread(hub.gpus)) if x["id"] == mid)
            return JSONResponse({**hub.model_config(m), "kv_types": hub.KV_TYPES, "up": st["up"], "device": st["device"],
                                 "command": " ".join(hub.llama_cmd(lib, m, st["device"] or st["want"] or m["devices"][0])[0])})
        if re.fullmatch(r"/meter/api/hub/models/[\w-]+", path) and request.method == "POST":  # edit a model you added
            lib, mid = hub.library(), path.rsplit("/", 1)[1]
            m = next((x for x in lib["models"] if x["id"] == mid), None)
            if m is None or not m.get("custom"):
                return JSONResponse({"error": "only models added here can be edited"}, 400)
            try:
                body = await request.json()
                model_file = m["args"][m["args"].index("-m") + 1]
                others = {**lib, "models": [x for x in lib["models"] if x["id"] != mid]}
                new = hub.parse_new_model(others, {**body, "path": model_file, "engine": "whisper" if m.get("exe") else "llama"})
            except (ValueError, AttributeError, json.JSONDecodeError) as e:
                return JSONResponse({"error": str(e)}, 400)
            new |= {"id": mid, "port": m["port"]}  # same id and port: wiring, prices and counts stay
            lib["models"][lib["models"].index(m)] = new
            hub.save_library(lib)
            return JSONResponse({**new, "restart": True})
        if path.startswith("/meter/api/hub/models/") and request.method == "DELETE":
            lib, mid = hub.library(), path.rsplit("/", 1)[1]
            m = next((x for x in lib["models"] if x["id"] == mid), None)
            if m is None:
                return JSONResponse({"error": f"no model {mid}"}, 404)
            st = next(x for x in hub.status(lib, await asyncio.to_thread(hub.gpus)) if x["id"] == mid)
            if m.get("locked") or st["up"] or mid == "strata":
                return JSONResponse({"error": "stop it first (Strata and locked models stay)"}, 400)
            lib["models"].remove(m)
            place = hub.placement()
            if place.pop(mid, None) is not None:
                hub._save(hub.PLACEMENT, place)
            for x in lib.get("ports", []):
                if x.get("model") == mid:
                    x["model"] = None
            hub.save_library(lib)
            return JSONResponse({"ok": True})
        if path == "/meter/api/hub/layouts":
            if request.method == "POST":
                try:
                    body = await request.json()
                    lay = hub.snapshot_layout(hub.library(), await asyncio.to_thread(hub.gpus), str(body.get("name", "")).strip(),
                                              str(body.get("description", "")).strip(), load_mode())
                except (ValueError, AttributeError) as e:
                    return JSONResponse({"error": str(e)}, 400)
                hub.save_layouts([*hub.layouts(), lay])
            return JSONResponse({"layouts": hub.layouts()})
        if path.startswith("/meter/api/hub/layouts/") and request.method in ("POST", "DELETE"):
            lid, *rest = path.removeprefix("/meter/api/hub/layouts/").split("/")
            items = hub.layouts()
            lay = next((x for x in items if x["id"] == lid), None)
            if lay is None:
                return JSONResponse({"error": f"no layout {lid}"}, 404)
            if request.method == "DELETE":
                if lay.get("builtin"):
                    return JSONResponse({"error": "built-in layouts stay"}, 400)
                hub.save_layouts([x for x in items if x["id"] != lid])
                return JSONResponse({"ok": True})
            if rest == ["apply"]:
                return JSONResponse({"results": await asyncio.to_thread(self.apply_layout, lay)})
            if rest == ["edit"]:
                try:
                    items = hub.edit_layout(items, lid, await request.json(), hub.library(), parse_strata)
                except (ValueError, json.JSONDecodeError) as e:
                    return JSONResponse({"error": str(e)}, 400)
                hub.save_layouts(items)
                return JSONResponse({"layouts": items})
            return JSONResponse({"error": "not found"}, 404)
        if path == "/meter/api/backup":
            extra = {"prices": PRICES}
            if request.method == "GET":
                return JSONResponse(hub.backup(extra), headers={"Content-Disposition": f'attachment; filename="local-ai-hub-{time.strftime("%Y%m%d")}.json"'})
            if request.method == "POST":
                try:
                    done = hub.restore(await request.json(), extra)
                except (ValueError, json.JSONDecodeError) as e:
                    return JSONResponse({"error": str(e)}, 400)
                await self.sync_ports()
                return JSONResponse({"restored": done})
        if path == "/meter/api/bench":
            if request.method == "GET":
                hist = [json.loads(l) for l in BENCH_LOG.read_text().splitlines()[-30:]] if BENCH_LOG.exists() else []
                return JSONResponse({**self.bench, "history": hist[::-1]})
            if request.method == "DELETE":
                if self.bench_cancel:
                    self.bench_cancel.set()
                return JSONResponse({"ok": True})
            if request.method == "POST":
                if self.bench["state"] == "running":
                    return JSONResponse({"error": "a benchmark is already running"}, 409)
                try:
                    job = parse_bench(await request.json())
                except (ValueError, json.JSONDecodeError) as e:
                    return JSONResponse({"error": str(e)}, 400)
                self.bench_cancel = threading.Event()
                self.bench = {"state": "running", "results": [], "log": [], "job": job, "current": None, "started": time.time()}
                full = {**job, "cancel": self.bench_cancel, "stop_port": stop_port, "resume": lambda dev: self.place(job["model"], dev)}

                def go():
                    try:
                        bench.run(full, self.bench, STATE)
                        self.bench["state"] = "cancelled" if self.bench_cancel.is_set() else "done"
                    except Exception as e:
                        self.bench["state"], self.bench["error"] = "error", str(e)[:300]
                        self.bench["log"].append(time.strftime("%H:%M:%S ") + "Stopped: " + str(e)[:300])
                    self.bench["finished"] = time.time()
                    with BENCH_LOG.open("a") as f:
                        f.write(json.dumps({k: self.bench.get(k) for k in ("state", "job", "results", "started", "finished", "error")}) + "\n")
                threading.Thread(target=go, daemon=True).start()
                return JSONResponse({"ok": True})
        if path in ("/meter/api/catalog", "/meter/api/catalog.md"):  # the dashboard's preview of what agents see
            c = await self.catalog(None)
            return PlainTextResponse(catalog_md(c), media_type="text/markdown") if path.endswith(".md") else JSONResponse(c)
        if path == "/meter/api/alerts":
            if request.method == "DELETE":
                self.alerts.clear()
            return JSONResponse({"alerts": self.alerts})
        if path == "/meter/api/monitor" and request.method == "GET":
            async def stream():
                cache, lib_t = {}, 0.0
                lib = hub.library()
                while not await request.is_disconnected():
                    if time.time() - lib_t > 10:
                        lib, lib_t = hub.library(), time.time()
                    sample = await asyncio.to_thread(hub.monitor_sample, lib, cache)
                    yield f"data: {json.dumps(sample)}\n\n"
                    await asyncio.sleep(float(hub.settings()["monitor_seconds"]))
            return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})
        if path == "/meter/api/speed" and request.method == "GET":
            hours = {"hour": 1, "day": 24, "week": 168}.get(request.query_params.get("range"))
            return JSONResponse(await asyncio.to_thread(performance, time.time() - hours * 3600 if hours else 0))
        if path == "/meter/api/prices" and request.method == "POST":
            try:
                body = await request.json()
                prices = {**parse_price(body), "models": {n: parse_price(r) for n, r in (body.get("models") or {}).items() if n in targets()}}
            except (ValueError, AttributeError):
                return JSONResponse({"error": "prices: two numbers, US$ per 1M tokens, 0 or more"}, 400)
            _save(PRICES, prices)
            return JSONResponse(prices)
        if path.startswith("/meter/api/engine/") and request.method == "POST":
            port = request.path_params["p"].removeprefix("meter/api/engine/")
            if port not in {str(port_of(UPSTREAM)), *(str(port_of(t["url"])) for t in targets().values()), *(str(x["port"]) for x in hub.library().get("ports", []))}:
                return JSONResponse({"error": "not a model this meter controls"}, 404)
            action = (await request.json()).get("action")
            if action == "stop":
                return JSONResponse({"stopped": await asyncio.to_thread(self.stop_model, int(port))})
            if action == "start":
                self.start(int(port))
                return JSONResponse({"starting": True})
            return JSONResponse({"error": "action: start or stop"}, 400)
        if path == "/meter/api/mode" and request.method == "POST" and STRATA_CONFIG:
            try:
                body = await request.json()
                m = load_mode()
                if body.get("mode") == "agentic":
                    m = {**m, "mode": "agentic", "agentic": parse_agentic(body) if "ctx" in body else m["agentic"]}
                elif body.get("mode") == "aegis":
                    m = {**m, "mode": "aegis"}
                else:
                    raise ValueError
            except (ValueError, TypeError, AttributeError):
                return JSONResponse({"error": f"mode: aegis, or agentic with ctx in {CONTEXTS} and slots 1-6"}, 400)
            await self.switch(m)
            return JSONResponse(m)
        if path == "/meter/api/keys" and request.method == "POST":
            try:
                key = new_key(self.keys, str((await request.json()).get("name", "")).strip())
            except ValueError as e:
                return JSONResponse({"error": str(e)}, 400)
            return JSONResponse({"key": key})
        if path.startswith("/meter/api/keys/") and request.method == "DELETE":
            name = request.path_params["p"].removeprefix("meter/api/keys/")  # already %-decoded
            if self.keys.pop(name, None) is None:
                return JSONResponse({"error": f"no key named {name}"}, 404)
            _save(KEYS, self.keys)
            return JSONResponse({"ok": True})
        return JSONResponse({"error": "not found"}, 404)

    async def sync_ports(self) -> None:
        """Listen on every hub port in the library (8181 is uvicorn.run's own) and close removed ones."""
        want = {x["port"]: x for x in hub.library().get("ports", []) if not x.get("main")}
        for port, (server, task, host) in list(self.servers.items()):
            if port not in want or want[port]["host"] != host:
                server.should_exit = True
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(task, 10)
                del self.servers[port]
        for port, row in want.items():
            if port in self.servers:
                continue
            async def app(scope, receive, send, port=port):
                if scope["type"] == "http":
                    from starlette.requests import Request
                    await (await self.handle(Request(scope, receive), port))(scope, receive, send)
            server = QuietServer(uvicorn.Config(app, host=row["host"], port=port, lifespan="off", log_level="warning", access_log=False))
            async def serve(server=server):
                with contextlib.suppress(SystemExit):  # uvicorn exits on a failed bind; that must not end the hub
                    await server.serve()
            task = asyncio.create_task(serve())
            await asyncio.sleep(0.3)
            if task.done():  # could not bind (uvicorn logs and exits)
                self.port_errors[port] = f"could not listen on {row['host']}:{port} (in use?)"
                continue
            self.port_errors.pop(port, None)
            self.servers[port] = (server, task, row["host"])

    async def handle(self, request, port: int = MAIN_PORT):
        path = request.url.path
        name = None
        if port == MAIN_PORT and (path == "/meter" or path.startswith(("/meter/api/", "/meter/vendor/"))):
            return await self.admin(request)
        lib = hub.library()  # shortcut: read per request (a small file); cache by mtime if it ever shows in profiles
        sock = next((x for x in lib.get("ports", []) if x["port"] == port), {"key": True})
        model = hub.wired(lib, port)
        # Side ports: callers on this PC (AEGIS, the LAYA trial) need no key; LAN callers do, and any key sent is checked and counted.
        local = (request.client.host if request.client else "") in ("127.0.0.1", "::1")
        sent = bool(request.headers.get("x-api-key") or request.headers.get("authorization"))
        if path != "/health" and sock.get("key") and (sock.get("main") or not local or sent):
            self.keys = load_keys()  # `add` from the CLI works without a restart
            name = who(request.headers, self.keys)
            if name is None:
                return JSONResponse({"error": {"message": "invalid or missing API key", "type": "authentication_error"}}, 401)
            if path == "/meter/usage" and port == MAIN_PORT:
                return JSONResponse(self.usage)
            if port == MAIN_PORT and path in ("/v1/hub", "/v1/hub.md") and request.method == "GET":
                c = await self.catalog(name)
                return PlainTextResponse(catalog_md(c), media_type="text/markdown") if path.endswith(".md") else JSONResponse(c)
        if model is None:
            return JSONResponse({"error": {"message": f"no model is wired to port {port}"}}, 503)
        req = self.http.build_request(request.method, f"http://127.0.0.1:{model['port']}{path}", params=request.query_params,
                                      headers=[(k, v) for k, v in request.headers.items() if k.lower() not in HOP],
                                      content=await request.body())
        if model["id"] == "strata" and request.method == "POST":
            self.strata_open.add(req)
        opened = len(self.strata_open) if req in self.strata_open else 0
        try:
            up = await self.http.send(req, stream=True)
        except asyncio.CancelledError:
            self.strata_open.discard(req)
            raise
        except httpx.HTTPError as e:
            self.strata_open.discard(req)
            return JSONResponse({"error": {"message": f"{model['name']} unreachable: {e}"}}, 502)
        if model.get("text_prefix") and path.endswith("/audio/transcriptions") and "json" in up.headers.get("content-type", ""):
            # A model that tags its transcript (Qwen3-ASR: "language English<asr_text>..."): drop the tag, keep the language
            try:
                out = json.loads(await up.aread())
                tag = re.match(model["text_prefix"], out.get("text", ""))
                if tag:
                    out["text"] = out["text"][tag.end():]
                    out["language"] = tag.group(0).split("<")[0].removeprefix("language ").strip().lower()
                return JSONResponse(out, up.status_code)
            except ValueError:
                return JSONResponse({"error": {"message": f"{model['name']} sent a reply that is not JSON"}}, 502)
            finally:
                await up.aclose()
        seen, buf, body = [0, 0, None], bytearray(), bytearray()
        is_json = "json" in up.headers.get("content-type", "")

        async def relay():
            try:
                async for chunk in up.aiter_raw():
                    if is_json:
                        body.extend(chunk)
                    else:
                        scan(chunk, buf, seen)
                    yield chunk
            finally:
                self.strata_open.discard(req)

        # shortcut: a stream the client cuts off counts as a request with 0 tokens (Strata sends usage only at the end);
        # estimate from the streamed chunks if agents often cancel mid-answer.
        async def count():  # runs once the response ends, also when the client left mid-stream
            self.strata_open.discard(req)
            await up.aclose()
            if name is None:
                return
            if is_json and body:
                try:
                    usage_of(json.loads(body), seen)
                except ValueError:
                    pass
            if seen[:2] != [0, 0] or request.method == "POST":
                await self.add(name, seen, opened)

        headers = {k: v for k, v in up.headers.items() if k.lower() not in HOP | {"content-encoding"}}
        return StreamingResponse(relay(), up.status_code, headers, background=BackgroundTask(count))


def main() -> None:
    if sys.argv[1:2] == ["add"] and len(sys.argv) == 3:
        try:
            print(new_key(load_keys(), sys.argv[2]))
        except ValueError as e:
            sys.exit(str(e))
        return
    if sys.argv[1:2] == ["remove"] and len(sys.argv) == 3:
        keys = load_keys()
        if keys.pop(sys.argv[2], None) is None:
            sys.exit(f"no key named {sys.argv[2]}")
        _save(KEYS, keys)
        return
    if sys.argv[1:] == ["usage"]:
        usage = json.loads(USAGE.read_text()) if USAGE.exists() else {}
        print(f"{'key':<16}{'requests':>10}{'input':>14}{'output':>14}")
        for n, r in sorted(usage.items()):
            print(f"{n:<16}{r['requests']:>10}{r['input_tokens']:>14,}{r['output_tokens']:>14,}")
        return
    meter = Meter()
    @contextlib.asynccontextmanager
    async def lifespan(app):
        task = asyncio.create_task(meter.watch())
        guard = asyncio.create_task(meter.guard())
        await meter.sync_ports()
        await asyncio.to_thread(meter.autostart)
        yield
        task.cancel(); guard.cancel()
        for server, _, _ in meter.servers.values():
            server.should_exit = True

    app = Starlette(routes=[WebSocketRoute("/meter/api/term/{kind}", terminal),
                            Route("/{p:path}", meter.handle, methods=["GET", "POST", "PUT", "DELETE", "OPTIONS", "HEAD"])],
                    lifespan=lifespan)
    uvicorn.run(app, host=os.environ.get("STRATA_METER_HOST", "0.0.0.0"), port=MAIN_PORT,
                log_level="warning", access_log=False, timeout_graceful_shutdown=5)  # without a limit an open Monitor tab kept the old hub, and its ports, alive


if __name__ == "__main__":
    main()
