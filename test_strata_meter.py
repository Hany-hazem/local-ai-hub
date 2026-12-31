import importlib.util, json
from pathlib import Path

spec = importlib.util.spec_from_file_location("strata_meter", Path(__file__).with_name("strata_meter.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_openai_json_and_llamacpp():
    seen = [0, 0]
    m.usage_of({"usage": {"prompt_tokens": 1104, "completion_tokens": 21, "prompt_tokens_details": {"cached_tokens": 993}}}, seen)
    assert seen == [1104, 21]
    seen = [0, 0]
    m.usage_of({"content": "x", "tokens_evaluated": 50, "tokens_predicted": 7}, seen)
    assert seen == [50, 7]


def test_anthropic_stream_split_over_events_and_chunks():
    events = [{"type": "message_start", "message": {"usage": {"input_tokens": 23, "output_tokens": 0}}},
              {"type": "message_delta", "usage": {"input_tokens": 1, "cache_creation_input_tokens": 3,
                                                  "cache_read_input_tokens": 19, "output_tokens": 5}}]
    raw = b"".join(b"event: x\ndata: " + json.dumps(e).encode() + b"\n\n" for e in events)
    seen, buf = [0, 0], bytearray()
    for i in range(0, len(raw), 7):  # cut mid-line, as the network does
        m.scan(raw[i:i + 7], buf, seen)
    assert seen == [23, 5]


def test_key_lookup():
    keys = {"aegis": "sk-a", "hermes": "sk-h"}
    assert m.who({"authorization": "Bearer sk-h"}, keys) == "hermes"
    assert m.who({"x-api-key": "sk-a"}, keys) == "aegis"
    assert m.who({"authorization": "Bearer nope"}, keys) is None
    assert m.who({}, keys) is None


class Req:  # the bits of a Starlette request local_admin reads
    def __init__(self, ip, host, origin=None):
        self.client = type("C", (), {"host": ip})()
        self.headers = {"host": host, **({"origin": origin} if origin else {})}


def test_dashboard_is_this_pc_only():
    assert m.local_admin(Req("127.0.0.1", "127.0.0.1:8181"))
    assert m.local_admin(Req("127.0.0.1", "localhost:8181", "http://localhost:8181"))
    assert not m.local_admin(Req("192.168.1.50", "192.168.1.10:8181"))            # another machine
    assert not m.local_admin(Req("127.0.0.1", "evil.example:8181"))                 # DNS rebinding
    assert not m.local_admin(Req("127.0.0.1", "127.0.0.1:8181", "https://evil.example"))  # another site's page


def test_key_names(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "KEYS", tmp_path / "keys.json")
    keys = {}
    assert m.new_key(keys, "hermes").startswith("sk-") and "hermes" in keys
    for bad in ("", "hermes", " x", "a/b", "x" * 41):
        try:
            m.new_key(keys, bad)
            raise AssertionError(bad)
        except ValueError:
            pass


def test_watched_server_counters_survive_restarts():
    assert m.prom("# HELP x\nllamacpp:prompt_tokens_total 525\nllamacpp:tokens_predicted_total 17\nother 3\n") == \
        {"prompt_tokens_total": 525.0, "tokens_predicted_total": 17.0}
    row = {}
    m.fold(row, 100, 10, 1.0)       # first look (also: the meter restarted with nothing saved)
    m.fold(row, 150, 12, 2.0)       # grew
    m.fold(row, 150, 12, 3.0)       # idle: last_used stays
    m.fold(row, 30, 4, 4.0)         # the server restarted: counters began again
    assert (row["input_tokens"], row["output_tokens"], row["last_used"]) == (180, 16, 4.0)


def test_prices_and_request_log(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "PRICES", tmp_path / "prices.json")
    monkeypatch.setattr(m, "REQUESTS", tmp_path / "requests.jsonl")
    monkeypatch.setattr(m, "targets", lambda: {"judge": {"name": "J", "url": "http://x"}, "judge1": {"name": "Q", "url": "http://y"}})
    zero = {"input_per_m": 0.0, "output_per_m": 0.0}
    assert m.load_prices() == {**m.DEFAULT_PRICES, "models": {"judge": zero, "judge1": zero}} and m.recent() == []
    (tmp_path / "prices.json").write_text('{"input_per_m": 0.1, "output_per_m": 0.4, "models": {"judge": {"input_per_m": 0.2, "output_per_m": 0.2}, "gone": {}, "Judge 1 · Qwen3Guard": {"input_per_m": 0.05, "output_per_m": 0.4}}}')
    assert m.load_prices() == {"input_per_m": 0.1, "output_per_m": 0.4, "models": {"judge": {"input_per_m": 0.2, "output_per_m": 0.2},
                                                                              "judge1": {"input_per_m": 0.05, "output_per_m": 0.4}}}  # old name kept
    for bad in ({"input_per_m": -1, "output_per_m": 1}, {"input_per_m": "nan", "output_per_m": 1}, {"input_per_m": 1}, None):
        try:
            m.parse_price(bad)
            raise AssertionError(bad)
        except ValueError:
            pass
    (tmp_path / "requests.jsonl").write_text("".join(f'{{"t": {i}, "key": "a", "in": {i}, "out": 1}}\n' for i in range(150)))
    r = m.recent()
    assert len(r) == 100 and r[0]["t"] == 149 and r[-1]["t"] == 50  # newest first


def test_stop_port_ends_the_listener_and_its_children():
    import socket, subprocess, sys, time
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    # a parent that spawns a sleeping child, then listens: like Strata's server and its engine process
    code = (f"import socket,subprocess,time;c=subprocess.Popen(['sleep','60']);print(c.pid,flush=True);"
            f"s=socket.socket();s.bind(('127.0.0.1',{port}));s.listen();time.sleep(60)")
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    child = int(p.stdout.readline())
    for _ in range(50):
        if any(c.laddr.port == port for c in m.psutil.net_connections("tcp") if c.status == m.psutil.CONN_LISTEN): break
        time.sleep(0.1)
    assert m.stop_port(port)
    assert p.wait(5) is not None and not m.psutil.pid_exists(child) or m.psutil.Process(child).status() == "zombie"
    assert not m.stop_port(port)  # nothing listens any more


def test_agentic_settings_and_config(tmp_path, monkeypatch):
    import pytest
    assert m.parse_agentic({"ctx": "1048576", "slots": 5}) == {"ctx": 1048576, "slots": 5, "small_ctx": m.SMALL_CTX}
    assert m.parse_agentic({"ctx": 65536, "slots": 5, "small_ctx": 262144})["small_ctx"] == 65536   # never more than the big card
    for bad in ({"ctx": 1000, "slots": 1}, {"ctx": 262144, "slots": 7}, {"ctx": 262144, "slots": 0}):
        with pytest.raises(ValueError):
            m.parse_agentic(bad)
    base = tmp_path / "strata.json"
    base.write_text(json.dumps({"args": ["--kv", "int8", "--max-context", "262144"], "args_written": ["--max-context", "262144"],
                                "log": "/x/aegis.engine.log", "gpu": 0}))
    monkeypatch.setattr(m, "STRATA_CONFIG", str(base))
    monkeypatch.setattr(m, "AGENTIC_CONFIG", tmp_path / "agentic.json")
    m.write_agentic_config(524288)
    c = json.loads((tmp_path / "agentic.json").read_text())
    assert c["args"][:6] == ["--kv", "q4_0", "--max-context", "524288", "--conversation-cache-mib", "4096"] and c["args_written"][1] == "524288"
    assert c["log"] == "/x/agentic-512k.engine.log" and c["gpu"] == 0   # one card for Strata: no layer split
    assert c["args_written"][-len(m.HELPER_ARGS):] == m.HELPER_ARGS and c["env"]["CUDA_VISIBLE_DEVICES"] == "0,1"   # the 3060 as helper cache
    m.write_agentic_config(409600, 5)  # 5 slots in total: 3 on the 4070 Ti, 2 smaller ones on the 3060
    c = json.loads((tmp_path / "agentic.json").read_text())
    assert [x["gpus"] for x in c["replicas"]] == [[0], [1]] and c["replica_shared_arena"] and "CUDA_VISIBLE_DEVICES" not in c["env"]
    assert c["replicas"][0]["args"] == ["--batch", "3", "--conversation-cache-mib", "4096"] and c["replicas"][1]["args"] == ["--batch", "2", "--max-context", "131072"]
    assert "--expert-cache-device1" not in c["args"] and "--resident-experts" not in c["args"]
    m.write_agentic_config(262144, 5, 65536)
    assert json.loads((tmp_path / "agentic.json").read_text())["replicas"][1]["args"][-1] == "65536"
    assert m.context_bytes(409600, 5) == 5760 * (4 * 409600 + 3 * 131072) and m.context_bytes(524288, 2) == 5760 * 3 * 524288
    assert json.loads(base.read_text())["args"] == ["--kv", "int8", "--max-context", "262144"]  # the AEGIS config is never changed


def test_aegis_profile(tmp_path, monkeypatch):
    assert (m.AEGIS_CTX, m.AEGIS_SLOTS) == (16384, 8)
    assert m.AEGIS_JUDGE_CTX == 8 * 6144 and m.AEGIS_JUDGE_SLOTS == 8 and "q4_0" in m.AEGIS_JUDGE_KV
    base = tmp_path / "strata.json"
    base.write_text(json.dumps({"args": ["--kv", "int8", "--max-context", "262144"], "args_written": ["--max-context", "262144"],
                                "log": "/x/aegis.engine.log", "gpu": 0}))
    monkeypatch.setattr(m, "STRATA_CONFIG", str(base))
    monkeypatch.setattr(m, "AEGIS_CONFIG", tmp_path / "aegis.json")
    m.write_aegis_config()
    c = json.loads((tmp_path / "aegis.json").read_text())
    assert c["args"] == ["--kv", "int8", "--max-context", "16384"] and c["args_written"] == ["--max-context", "16384"]
    assert c["log"] == "/x/aegis-16k.engine.log" and c["gpu"] == 0
    assert "--expert-cache-device1" not in c["args"] and not c.get("env")  # no 3060 helper: the judges keep that card
    assert json.loads(base.read_text())["args"][3] == "262144"  # the base config is never changed


def test_hub_fit_and_commands(tmp_path, monkeypatch):
    import hub
    monkeypatch.setattr(hub, "LIBRARY", tmp_path / "models.json")
    lib = hub.library()  # writes the defaults
    assert (tmp_path / "models.json").exists() and {m["id"] for m in lib["models"]} >= {"strata", "judge1", "judge2", "kokoro"}
    j1 = next(m for m in lib["models"] if m["id"] == "judge1")
    u3060 = lib["devices"]["3060"]["uuid"]
    g = {"cards": {u3060: {"total": 12288, "used": 10000}}, "apps": {}}
    assert "needs" in hub.fits(lib, g, j1, "3060")  # 2,288 MiB free < 5,600
    g["cards"][u3060]["used"] = 1000
    assert hub.fits(lib, g, j1, "3060") is None
    cmd, env = hub.llama_cmd(lib, j1, "cpu")
    assert env["CUDA_VISIBLE_DEVICES"] == "" and cmd[-2:] == ["-ngl", "0"] and cmd[cmd.index("--port") + 1] == "28182"
    cmd, env = hub.llama_cmd(lib, j1, "3060")
    assert env["CUDA_VISIBLE_DEVICES"] == u3060 and cmd[-1] == "999"


def test_hub_ports_validate_and_wire(tmp_path, monkeypatch):
    import hub, pytest
    monkeypatch.setattr(hub, "LIBRARY", tmp_path / "models.json")
    monkeypatch.setattr(hub, "listeners", dict)
    lib = hub.library()
    assert hub.wired(lib, 8182)["port"] == 28182 and hub.wired(lib, 9999) is None
    row = hub.parse_port(lib, {"port": 8199, "model": "bge", "host": "0.0.0.0", "key": True, "name": "x"})
    assert row == {"port": 8199, "name": "x", "host": "0.0.0.0", "key": True, "model": "bge"}
    for bad, why in (({"port": 28182}, "model's own"), ({"port": 8182}, "already"), ({"port": 80}, "1024"),
                     ({"port": 8199, "model": "kokoro"}, "with a port"), ({"port": 8199, "host": "1.2.3.4"}, "host")):
        with pytest.raises(ValueError, match=why):
            hub.parse_port(lib, bad)
    main = hub.parse_port(lib, {"model": "judge1", "host": "127.0.0.1", "key": False}, 8181)
    assert main["host"] == "0.0.0.0" and main["key"] is True and main["model"] == "judge1"  # 8181: only the model changes


def test_hub_proxies_each_port_to_its_wired_model(tmp_path, monkeypatch):
    import asyncio, hub, socket
    from starlette.applications import Starlette
    from starlette.responses import PlainTextResponse
    from starlette.routing import Route
    import uvicorn

    def free():
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0)); return s.getsockname()[1]
    up_a, up_b, hub_port = free(), free(), free()
    monkeypatch.setattr(hub, "LIBRARY", tmp_path / "models.json")
    monkeypatch.setattr(m, "STATE", tmp_path)
    lib = hub.library()
    lib["models"] += [{"id": "a", "name": "A", "kind": "language", "port": up_a, "run": "llama", "devices": ["cpu"], "vram_mib": 1, "args": []},
                      {"id": "b", "name": "B", "kind": "language", "port": up_b, "run": "llama", "devices": ["cpu"], "vram_mib": 1, "args": []}]
    lib["ports"] = [lib["ports"][0], {"port": hub_port, "name": "t", "host": "127.0.0.1", "key": False, "model": "a"}]
    hub.save_library(lib)

    async def run():
        ups = []
        for p, tag in ((up_a, "A"), (up_b, "B")):
            app = Starlette(routes=[Route("/who", lambda r, tag=tag: PlainTextResponse(tag))])
            s = m.QuietServer(uvicorn.Config(app, host="127.0.0.1", port=p, log_level="warning"))
            ups.append(s); asyncio.create_task(s.serve())
        meter = m.Meter()
        await meter.sync_ports()
        await asyncio.sleep(0.5)
        import httpx
        async with httpx.AsyncClient() as c:
            first = (await c.get(f"http://127.0.0.1:{hub_port}/who")).text
            lib2 = hub.library(); next(x for x in lib2["ports"] if x["port"] == hub_port)["model"] = "b"; hub.save_library(lib2)
            second = (await c.get(f"http://127.0.0.1:{hub_port}/who")).text  # rewired: no restart needed
            lib2["ports"] = [x for x in lib2["ports"] if x["port"] != hub_port]; hub.save_library(lib2)
            await meter.sync_ports()
            try:
                await c.get(f"http://127.0.0.1:{hub_port}/who", timeout=1); closed = False
            except httpx.HTTPError:
                closed = True
        for s in ups:
            s.should_exit = True
        await asyncio.sleep(0.3)
        return first, second, closed
    assert asyncio.run(run()) == ("A", "B", True)


def test_hub_other_servers_use_their_own_flags(tmp_path, monkeypatch):
    import hub
    monkeypatch.setattr(hub, "LIBRARY", tmp_path / "models.json")
    lib = hub.library()
    w = next(x for x in lib["models"] if x["id"] == "whisper")
    cmd, _ = hub.llama_cmd(lib, w, "cpu")
    assert cmd[0].endswith("whisper-server") and cmd[-1] == "-ng" and "-ngl" not in cmd and "--metrics" not in cmd
    cmd, _ = hub.llama_cmd(lib, w, "3060")
    assert cmd[-1] == "8" and "-ng" not in cmd  # GPU: no extra flags, the card comes from CUDA_VISIBLE_DEVICES


def test_hub_scan_add_model_and_layouts(tmp_path, monkeypatch):
    import strata_meter as sm
    import hub, os, pytest
    for k, v in (("LIBRARY", "models.json"), ("SETTINGS", "settings.json"), ("LAYOUTS", "layouts.json"), ("PLACEMENT", "placement.json")):
        monkeypatch.setattr(hub, k, tmp_path / v)
    monkeypatch.setattr(hub, "listeners", dict)
    drive = tmp_path / "drive" / "m"
    drive.mkdir(parents=True)
    for f in ("Foo-7B-Q4.gguf", "mmproj-Foo.gguf", "Big-00001-of-00003.gguf", "Big-00002-of-00003.gguf", "ggml-whisper-small.bin", "notes.txt"):
        (drive / f).write_bytes(b"")
        os.truncate(drive / f, 25 << 20)  # sparse 25 MB: above the 20 MB "not a model" floor
    (drive / "link.gguf").symlink_to(drive / "Foo-7B-Q4.gguf")  # the same file twice: listed once
    files = hub.scan([str(tmp_path / "drive")])
    assert sorted(f["name"] for f in files) == ["Big-00001-of-00003.gguf", "Foo-7B-Q4.gguf", "ggml-whisper-small.bin"] or \
           sorted(f["name"] for f in files) == ["Big-00001-of-00003.gguf", "ggml-whisper-small.bin", "link.gguf"]
    big = next(f for f in files if f["name"].startswith("Big"))
    assert big["size"] == 2 * (25 << 20) and big["mmproj"] == [str(drive / "mmproj-Foo.gguf")]
    lib = hub.library()
    m = hub.parse_new_model(lib, {"name": "Foo 7B", "path": str(drive / "Foo-7B-Q4.gguf"), "kind": "language", "ctx": 4096,
                                  "mmproj": str(drive / "mmproj-Foo.gguf"), "args": "--jinja -t 8"})
    assert m["id"] == "foo-7b" and m["port"] == 28200 and m["args"] == ["-m", str(drive / "Foo-7B-Q4.gguf"), "--mmproj", str(drive / "mmproj-Foo.gguf"),
                                                                       "-c", "4096", "--jinja", "-t", "8"]
    w = hub.parse_new_model(lib, {"name": "W", "path": str(drive / "ggml-whisper-small.bin"), "engine": "whisper", "kind": "voice in"})
    assert w["exe"].endswith("whisper-server") and "--inference-path" in w["args"]
    for bad, why in (({"name": "x", "path": "/nope.gguf"}, "path"), ({"name": "", "path": str(drive / "Foo-7B-Q4.gguf")}, "name"),
                     ({"name": "x", "path": str(drive / "Foo-7B-Q4.gguf"), "args": "--port 1"}, "args"),
                     ({"name": "x", "path": str(drive / "Foo-7B-Q4.gguf"), "kind": "magic"}, "kind")):
        with pytest.raises(ValueError, match=why):
            hub.parse_new_model(lib, bad)
    assert [x["id"] for x in hub.layouts()] == ["aegis", "agentic-5", "agentic-1m"]
    g = {"cards": {}, "apps": {}}
    lay = hub.snapshot_layout(lib, g, "Mine", "test", {"mode": "agentic", "agentic": {"ctx": 524288, "slots": 2}})
    assert lay["id"] == "mine" and lay["strata"]["agentic"]["slots"] == 2 and lay["models"]["judge1"] is None
    new = hub.edit_layout([lay], "mine", {"strata": {"mode": "agentic", "agentic": {"ctx": 262144, "slots": 5, "small_ctx": 65536}},
                                          "models": {"strata": "4070", "judge1": "cpu"}, "ports": {"8182": None}}, lib, sm.parse_strata)[0]
    assert new["strata"]["agentic"] == {"ctx": 262144, "slots": 5, "small_ctx": 65536}
    assert new["models"] == {"strata": "4070", "judge1": "cpu"} and new["ports"] == {"8182": None} and new["name"] == "Mine"
    for bad in ({"models": {"strata": "cpu"}}, {"models": {"nope": None}}, {"ports": {"1": None}}, {"strata": {"mode": "x"}},
                {"strata": {"mode": "agentic", "agentic": {"ctx": 5, "slots": 1}}}, {"strata": {"mode": "agentic", "agentic": {}}}):
        with pytest.raises(ValueError):
            hub.edit_layout([lay], "mine", bad, lib, sm.parse_strata)
    with pytest.raises(ValueError):
        hub.snapshot_layout(lib, g, "", "", {"mode": "aegis", "agentic": {}})
    assert hub.parse_settings({"folders": ["/a", "/a", "/b"], "monitor_seconds": 1})["folders"] == ["/a", "/b"]
    with pytest.raises(ValueError):
        hub.parse_settings({"folders": ["relative"]})


def test_model_config_round_trip_and_checks():
    import hub, pytest
    m = {"id": "j", "run": "llama", "args": ["-m", "/x.gguf", "-c", "49152", "--parallel", "8", "-ctk", "q4_0", "-ctv", "q4_0", "--jinja"]}
    c = hub.model_config(m)
    assert (c["ctx"], c["parallel"], c["ctk"], c["fa"], c["ngl"], c["extra"]) == (49152, 8, "q4_0", "on", 999, "--jinja")
    new = hub.parse_config(m, {"ctx": 32768, "parallel": 4, "ngl": 20, "threads": None})
    assert new["args"][:2] == ["-m", "/x.gguf"] and "32768" in new["args"] and new["args"][-1] == "--jinja"
    assert new["gpu_args"] == ["-ngl", "20"] and hub.model_config(new)["parallel"] == 4
    for bad in ({"ctk": "q3"}, {"fa": "off"}, {"ctx": 1000, "parallel": 8}, {"extra": "--port 9"}, {"ubatch": 4096, "batch": 512}):
        with pytest.raises(ValueError):
            hub.parse_config(m, bad)
    w = {"id": "w", "run": "llama", "exe": "/w", "args": ["-m", "/w.bin", "--inference-path", "/v1/a", "-l", "auto", "--convert", "-t", "8"]}
    assert hub.parse_config(w, {"threads": 12})["args"] == ["-m", "/w.bin", "--inference-path", "/v1/a", "-l", "auto", "--convert", "-t", "12"]


def test_agent_catalog_markdown_and_api_styles():
    import strata_meter as sm
    assert sm.api_of({"id": "laya", "kind": "decision", "run": "systemd"})["headers"] == {"X-Laya-Local": "1"}
    assert sm.api_of({"id": "w", "kind": "voice in", "run": "llama"})["style"] == "openai-transcriptions"
    assert "Safety: Safe" in sm.api_of({"id": "j", "name": "Qwen3Guard", "kind": "judge", "run": "llama"})["notes"]
    assert "Safety: Safe" not in sm.api_of({"id": "n", "name": "Nemotron", "kind": "judge", "run": "llama"})["notes"]
    chat = {"id": "s", "name": "S", "kind": "language", "status": "running", "device": "GPU", "api": sm.api_of({"id": "s", "kind": "language", "run": "llama"}),
            "ports": [9], "context": 1000, "slots": 2, "context_per_slot": 500}
    md = sm.catalog_md({"name": "Local AI Hub", "about": "a", "how_to": ["h"], "ports": [{"port": 9, "name": "Chat", "url": "http://127.0.0.1:9", "lan_url": None,
          "needs_key": True, "key_on_this_pc": True, "model": chat, "example": "curl x"}], "models": [chat], "devices": [{"name": "GPU", "free_mib": 1, "total_mib": 2}],
          "strata": {}, "limits": ["l"], "you": None, "your_usage": None})
    assert "### 9 · Chat" in md and "this PC only" in md and "500 per request, 2 at once" in md and "required" in md


def test_strata_active_requests_counted(tmp_path, monkeypatch):
    """Open Strata requests are counted while they stream, and not any more when they end or fail."""
    import asyncio, httpx
    from starlette.requests import Request
    monkeypatch.setattr(m.hub, "library", lambda: {"models": [{"id": "strata", "name": "S", "port": 1}], "ports": [{"port": 9, "model": "strata"}]})

    class Slow(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"a"
            yield b"b"

    async def go():
        meter = m.Meter()
        ask = lambda: Request({"type": "http", "method": "POST", "path": "/v1/chat/completions", "query_string": b"", "headers": [],
                               "client": ("127.0.0.1", 1), "server": ("127.0.0.1", 9), "scheme": "http"}, receive)
        async def receive():
            return {"type": "http.request", "body": b"{}", "more_body": False}
        meter.http = httpx.AsyncClient(transport=httpx.MockTransport(lambda q: httpx.Response(200, stream=Slow())))
        r = await meter.handle(ask(), port=9)
        it = r.body_iterator
        await anext(it)
        assert len(meter.strata_open) == 1
        async for _ in it:
            pass
        assert not meter.strata_open

        def fail(q):
            raise httpx.ConnectError("down")
        meter.http = httpx.AsyncClient(transport=httpx.MockTransport(fail))
        assert (await meter.handle(ask(), port=9)).status_code == 502 and not meter.strata_open
    asyncio.run(go())


def test_speeds(tmp_path, monkeypatch):
    """Strata's timings are picked out of a stream, logged with the request, and turned into peaks and weighted averages."""
    import asyncio
    for a in ("REQUESTS", "USAGE"):
        monkeypatch.setattr(m, a, tmp_path / a)
    seen, buf = [0, 0, None], bytearray()
    t = {"prompt_n": 2000, "prompt_ms": 1000.0, "predicted_n": 100, "predicted_ms": 1000.0}
    m.scan(b"data: " + json.dumps({"usage": {"prompt_tokens": 40000, "completion_tokens": 100}, "timings": t}).encode() + b"\n", buf, seen)
    meter = m.Meter()
    async def go():
        await meter.add("a", seen, 1)
        await meter.add("b", [200000, 300, {**t, "prompt_n": 10, "predicted_n": 300}], 5)  # 300 tok/s; a 10-token read is not counted
        await meter.add("c", [5, 5, None], 1)                                             # no timings: logged, not counted
        await meter.add("d", [5, 5])
    asyncio.run(go())
    p = m.performance(0)
    assert p["requests"] == 2 and p["total"]["write"]["avg"] == 200 and p["total"]["write"]["peak"]["tok_s"] == 300
    assert p["total"]["write"]["peak"]["context"] == 200000 and p["total"]["write"]["peak"]["open"] == 5
    assert p["total"]["read"]["count"] == 1 and p["total"]["read"]["peak"]["tok_s"] == 2000
    assert [x["write"]["count"] for x in p["by_context"]] == [0, 1, 0, 1, 0] and [x["write"]["count"] for x in p["by_open"]] == [1, 0, 0, 0, 1]
    assert m.performance(9e12)["total"]["write"] == {"count": 0, "avg": None, "peak": None} and "perf" not in m.recent()[0]


def test_terminal_runs_and_only_for_this_page(tmp_path, monkeypatch):
    import pytest, term
    from starlette.applications import Starlette
    from starlette.routing import WebSocketRoute
    from starlette.testclient import TestClient
    from starlette.websockets import WebSocketDisconnect
    monkeypatch.setattr(m.hub, "settings", lambda: {"strata_dir": str(tmp_path)})
    monkeypatch.setattr(term, "command", lambda kind, *a: ["sh", "-c", "stty size; read x; echo got-$x-$STRATA_API_KEY."] if kind == "shell" else None)
    monkeypatch.setenv("STRATA_API_KEY", "secret")
    app = Starlette(routes=[WebSocketRoute("/meter/api/term/{kind}", m.terminal)])
    here = TestClient(app, base_url="http://127.0.0.1:8181", client=("127.0.0.1", 5))
    good = {"origin": "http://127.0.0.1:8181", "host": "127.0.0.1:8181"}
    out = b""
    with here.websocket_connect("/meter/api/term/shell?cols=91&rows=33", headers=good) as ws:
        while b"33 91" not in out:
            out += ws.receive_bytes()
        ws.send_bytes(b"hi\r")
        with pytest.raises(WebSocketDisconnect) as end:
            while True:
                out += ws.receive_bytes()
    assert b"got-hi-." in out and end.value.code == 1000 and not term.running
    lan = TestClient(app, base_url="http://127.0.0.1:8181", client=("192.168.1.9", 5))
    for client, path, headers in ((here, "shell", {"host": "127.0.0.1:8181"}), (here, "shell", {**good, "origin": "https://evil.example"}),
                                  (here, "shell", {"origin": "http://evil.example:8181", "host": "evil.example:8181"}), (lan, "shell", good), (here, "nope", good)):
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/meter/api/term/" + path, headers=headers) as ws:
                ws.receive_bytes()
