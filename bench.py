"""Benchmark and optimize: run a model with several configs and measure what matters.

Two ways:
  spawn  start a separate copy of a hub model per config on a spare port (28950-28999), measure, stop it.
         Measures load time, GPU/RAM use, prompt reading and generation speed, and total throughput with N requests at once.
  live   measure the server that is running now (any model, Strata included) without touching it.

Runs in a thread; `job["cancel"]` (a threading.Event) stops it between steps. Progress and results go into `state`.
"""
import concurrent.futures as cf
import json
import os
import random
import subprocess
import threading
import time
from pathlib import Path

import httpx
import psutil

import hub

BENCH_PORTS = range(28950, 29000)
WORDS = ("river stone market lantern orbit pepper canvas signal harbor meadow copper violet engine winter garden "
         "falcon ribbon marble tunnel compass anchor velvet summit prism cedar ember quartz willow").split()


def prompt(n_tokens: int, seed: int) -> str:
    """About n tokens of plain words; the seed makes each request different so no cache can help."""
    r = random.Random(seed)
    return f"[{seed}] " + " ".join(r.choice(WORDS) for _ in range(max(8, n_tokens - 8))) + "\nWrite a long story about these words."


def free_port() -> int:
    for p in BENCH_PORTS:
        if not hub.listener(p):
            return p
    raise RuntimeError("no free benchmark port in 28950-28999")


def tree_use(pid: int) -> tuple[dict, int]:
    """GPU MiB per device and RAM bytes of a process and its children."""
    lib, g = hub.library(), hub.gpus()
    by_uuid = {d["uuid"]: k for k, d in lib["devices"].items() if "uuid" in d}
    gpu, rss = {}, 0
    for p in hub._tree(pid):
        for u, mib in g["apps"].get(p, []):
            gpu[by_uuid.get(u, u)] = gpu.get(by_uuid.get(u, u), 0) + mib
        try:
            rss += psutil.Process(p).memory_info().rss
        except psutil.Error:
            pass
    return gpu, rss


def ok(r: httpx.Response) -> httpx.Response:
    """raise_for_status with the server's own message, which says why (e.g. input larger than the micro-batch)."""
    if r.status_code >= 400:
        try:
            msg = r.json().get("error", {})
            msg = msg.get("message", msg) if isinstance(msg, dict) else msg
        except Exception:
            msg = r.text
        raise RuntimeError(f"HTTP {r.status_code}: {str(msg)[:240]}")
    return r


def one_request(base: str, kind: str, n_prompt: int, n_gen: int, seed: int, live_chat: bool) -> dict:
    """One measured request. Returns prompt/gen token counts and speeds (tokens per second)."""
    t0 = time.perf_counter()
    if kind == "embeddings":
        texts = [prompt(n_prompt, seed * 100 + i) for i in range(8)]
        r = httpx.post(f"{base}/v1/embeddings", json={"input": texts}, timeout=600)
        r = ok(r).json()
        dt = time.perf_counter() - t0
        n = r.get("usage", {}).get("prompt_tokens") or n_prompt * 8
        return {"prompt_n": n, "pp": n / dt, "gen_n": 0, "tg": None, "wall": dt, "items_s": 8 / dt}
    if not live_chat:  # llama-server's own endpoint: exact timings, no chat template, EOS ignored so every run generates n_gen
        r = httpx.post(f"{base}/completion", json={"prompt": prompt(n_prompt, seed), "n_predict": n_gen, "cache_prompt": False,
                                                    "ignore_eos": True, "temperature": 0}, timeout=900)
        r = ok(r).json()
        t = r["timings"]
        return {"prompt_n": t["prompt_n"], "pp": t["prompt_per_second"], "gen_n": t["predicted_n"], "tg": t["predicted_per_second"],
                "wall": time.perf_counter() - t0}
    # Any OpenAI server (Strata): stream, so the first token's time splits reading the prompt from generating
    body = {"messages": [{"role": "user", "content": prompt(n_prompt, seed)}], "max_tokens": n_gen, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}}
    first, usage, chunks = None, {}, 0
    with httpx.stream("POST", f"{base}/v1/chat/completions", json=body, timeout=900) as r:
        if r.status_code >= 400:
            r.read()
            ok(r)
        for line in r.iter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            d = json.loads(line[6:])
            if d.get("usage"):
                usage = d["usage"]
            for c in d.get("choices", []):
                delta = c.get("delta", {})
                if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                    first = first or time.perf_counter()
                    chunks += 1
    end = time.perf_counter()
    first = first or end
    n_p, n_g = usage.get("prompt_tokens", n_prompt), usage.get("completion_tokens", chunks)
    return {"prompt_n": n_p, "pp": n_p / max(first - t0, 1e-6), "gen_n": n_g, "tg": max(n_g - 1, 0) / max(end - first, 1e-6) if n_g > 1 else None,
            "wall": end - t0}


def measure(base: str, kind: str, job: dict, live_chat: bool, log) -> dict:
    """Warm up once, then `repeats` rounds of `concurrency` requests at once. Speeds are per request; throughput is all requests."""
    n_p, n_g, conc = job["prompt_tokens"], job["gen_tokens"], job["concurrency"]
    one_request(base, kind, 32, 8, 1, live_chat)  # warm-up: first-use allocations and graph capture
    rounds = []
    for rep in range(job["repeats"]):
        if job["cancel"].is_set():
            break
        t0 = time.perf_counter()
        with cf.ThreadPoolExecutor(conc) as ex:
            res = list(ex.map(lambda i: one_request(base, kind, n_p, n_g, 1000 * (rep + 1) + i, live_chat), range(conc)))
        wall = time.perf_counter() - t0
        rounds.append({"res": res, "wall": wall})
        log(f"  round {rep + 1}: " + ", ".join(f"{x['tg']:.1f} t/s" if x["tg"] else f"{x['pp']:.0f} t/s read" for x in res))
    allres = [x for r in rounds for x in r["res"]]
    if not allres:
        raise RuntimeError("cancelled")
    avg = lambda k: sum(x[k] for x in allres if x[k] is not None) / max(1, sum(1 for x in allres if x[k] is not None)) if any(x[k] is not None for x in allres) else None
    gen_total = sum(x["gen_n"] for x in allres) or sum(x["prompt_n"] for x in allres)
    return {"pp": avg("pp"), "tg": avg("tg"), "throughput": gen_total / sum(r["wall"] for r in rounds),
            "latency": sum(x["wall"] for x in allres) / len(allres), "items_s": avg("items_s") if kind == "embeddings" else None}


def run(job: dict, state: dict, logdir: Path) -> None:
    """Run every variant of the job; fills state["results"] as it goes. The job carries stop_port(port) and
    resume(device) from the hub, so a paused model comes back the same way the dashboard starts it."""
    def log(msg):
        state["log"].append(time.strftime("%H:%M:%S ") + msg)
        del state["log"][:-300]

    lib = hub.library()
    m = next(x for x in lib["models"] if x["id"] == job["model"])
    paused = None
    try:
        if job["mode"] == "live":
            st = next(x for x in hub.status(lib, hub.gpus()) if x["id"] == m["id"])
            if not st["up"]:
                raise RuntimeError(f"{m['name']} is not running")
            port = m["port"]
            log(f"Measuring {m['name']} as it runs now (port {port})")
            r = {"label": "running now", "cfg": hub.model_config(m) if m["run"] == "llama" else {}, "device": st["device"], "load_s": None}
            gpu, rss = tree_use(st["pid"])
            r |= measure(f"http://127.0.0.1:{port}", m["kind"] if m["kind"] == "embeddings" else "chat", job, m["run"] == "strata", log)
            r |= {"gpu": gpu, "rss": rss, "ok": True}
            state["results"].append(r)
            return
        if job.get("pause_running"):
            st = next(x for x in hub.status(lib, hub.gpus()) if x["id"] == m["id"])
            if st["up"]:
                paused = st["device"]
                log(f"Pausing the running {m['name']} on {paused} for the test")
                job["stop_port"](m["port"])
                time.sleep(2)
        for i, v in enumerate(job["variants"]):
            if job["cancel"].is_set():
                log("Cancelled")
                break
            state["current"] = i
            r = {"label": v["label"], "cfg": v["cfg"], "device": job["device"], "ok": False}
            state["results"].append(r)
            try:
                mv = hub.parse_config(m, v["cfg"])
                if (why := hub.fits(lib, hub.gpus(), mv, job["device"])):
                    raise RuntimeError(f"does not fit: {why}")
                port = free_port()
                mv = {**mv, "port": port, "id": f"bench-{m['id']}"}
                cmd, env = hub.llama_cmd(lib, mv, job["device"])
                log(f"[{i + 1}/{len(job['variants'])}] {v['label']}: starting on {job['device']}")
                logf = logdir / f"bench-{m['id']}.log"
                with logf.open("w") as f:
                    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, start_new_session=True, env=env)
                t0 = time.time()
                try:
                    while True:
                        if proc.poll() is not None:
                            raise RuntimeError(hub.reason(logf.read_text(errors="replace")))
                        try:
                            if httpx.get(f"http://127.0.0.1:{port}/health", timeout=2).status_code == 200:
                                break
                        except httpx.HTTPError:
                            pass
                        if time.time() - t0 > 600 or job["cancel"].is_set():
                            raise RuntimeError("did not load in 10 minutes" if not job["cancel"].is_set() else "cancelled")
                        time.sleep(0.5)
                    r["load_s"] = time.time() - t0
                    r |= measure(f"http://127.0.0.1:{port}", "embeddings" if m["kind"] == "embeddings" else "chat", job, False, log)
                    r["gpu"], r["rss"] = tree_use(proc.pid)
                    r["ok"] = True
                    log(f"  -> {r['tg'] or 0:.1f} t/s generating, {r['pp'] or 0:.0f} t/s reading, {sum(r['gpu'].values()):,} MiB GPU")
                finally:
                    pids = hub._tree(proc.pid)
                    job["stop_port"](port)
                    with __import__("contextlib").suppress(Exception):
                        proc.kill()
                        proc.wait(10)
                    for _ in range(30):  # the driver frees GPU memory a moment after exit: wait, or the next copy may not fit
                        if not set(pids) & set(hub.gpus()["apps"]):
                            break
                        time.sleep(0.5)
            except Exception as e:  # one bad config must not end the run
                r["error"] = str(e)[:300]
                log(f"  -> failed: {r['error']}")
    finally:
        if paused:
            log(f"Starting {m['name']} again on {paused}")
            job["resume"](paused)
        state["current"] = None
