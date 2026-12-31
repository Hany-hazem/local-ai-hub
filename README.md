# Local AI Hub

One place to run, watch and share the AI models on a Linux PC with NVIDIA GPUs.

Apps and agents call fixed ports. The hub decides which model answers each port and which device that model runs on, so you can move or swap models without changing any app. It also gives each agent its own API key and counts its tokens.

Built for one PC: an RTX 4070 Ti SUPER (16 GB), an RTX 3060 (12 GB) and 64 GB of RAM. See [Using it on another PC](#using-it-on-another-pc) before running it elsewhere.

## What it does

- **Models:** drag a model onto a GPU, the CPU, or back to the library to stop it. Several can move at once. The hub refuses a move that doesn't fit and says why.
- **Ports:** fixed addresses for apps, each wired to a model. Rewiring takes effect immediately.
- **Layouts:** saved setups (which models run where, plus Strata's context and slots) that you switch with one click.
- **Keys and usage:** one API key per agent, with token counts and what the same tokens would cost in the cloud.
- **Agent catalog:** agents read `/v1/hub.md` to learn which models and ports exist and how to call them.
- **Live engine:** Strata's own terminal monitor (slots, reading and writing speed, queue) and a shell, inside the dashboard. This PC only.
- **Monitor:** live GPU, CPU and RAM use, and every model process.
- **Speed:** peak and average writing and reading speed of real Strata requests, by context size and by how many ran at once.
- **Benchmark:** tries different settings on a temporary copy of a model and saves the best.
- **Crash watch:** notifies you when a model dies, with the reason from its log, and can restart it.

## How it fits together

```text
agents and apps
      │
      ▼
hub ports ──────────────► models (listen on this PC only)
8181  chat + dashboard    Strata            8180
8182  judge 1             llama-server      28182
8183  judge 2             llama-server      28183
8185  embeddings, small   llama-server      28185
8186  embeddings, Gemma   llama-server      28186
8190  speech to text      whisper-server    28190
```

These are the ports a new install starts with. Add, rename or rewire them in the Ports tab.

[Strata](https://github.com/Niko1221/Strata) runs the large chat model. Small models run on [llama.cpp](https://github.com/ggml-org/llama.cpp) or whisper.cpp, or as your own systemd user services.

## Requirements

- Linux with systemd, and NVIDIA GPUs with `nvidia-smi`
- [uv](https://docs.astral.sh/uv/), which installs the Python packages on first start
- `llama-server` from llama.cpp, for the small models
- A Strata checkout, its engine and a run config, for the chat model
- Optional: `whisper-server` for speech, `nvtop` for the Monitor tab, Rust and WebKitGTK 4.1 for the desktop window

## Install

1. Clone the repo. The launch scripts and the service file expect this folder:

   ```bash
   git clone https://github.com/Hany-hazem/local-ai-hub.git ~/ai-models/strata-meter
   ```

2. Install the service, and set the path to your Strata run config in it:

   ```bash
   cp ~/ai-models/strata-meter/strata-meter.service ~/.config/systemd/user/
   ```

3. Start it, now and at every login:

   ```bash
   systemctl --user daemon-reload && systemctl --user enable --now strata-meter
   ```

4. Open <http://127.0.0.1:8181/meter>. In **Settings**, set your model folders and the paths to `llama-server`, `whisper-server` and Strata.

5. Optional: build the small desktop window, which uses less memory than a browser:

   ```bash
   cargo build --release --manifest-path ~/ai-models/strata-meter/meter-window/Cargo.toml
   ```

## Connect an agent

1. In **Keys & usage**, create a key for the agent.
2. Give the agent the base URL `http://<this PC's address>:8181/v1` and the key. The API is OpenAI-compatible.
3. To let it find the other models itself, tell it to read the catalog:

   ```bash
   curl -H "Authorization: Bearer <key>" http://127.0.0.1:8181/v1/hub.md
   ```

   `/v1/hub` returns the same information as JSON.

## Access and security

- **8181 always needs a key** for model requests.
- **The dashboard and its controls work only on this PC.** Requests from other machines are refused.
- **Other hub ports** listen on this PC only by default. You can open one to the local network in the Ports tab.
- **With the key option on,** other machines need a key on those ports. Programs on this PC don't, but any key they send is checked.
- **Traffic is plain HTTP.** Use it on a network you trust, and don't expose the ports to the internet.
- **Keys are stored as plain text** in `~/.local/state/strata-meter/keys.json`, outside this repo. Backups made in Settings never include them.

## Strata modes

| Mode | Strata | Second GPU |
|---|---|---|
| AEGIS | 16K context × 8 slots, for many small requests | Runs the two judge models |
| Agentic, 1 to 3 slots | 64K to 1M context per slot | Holds extra experts for Strata |
| Agentic, 4 to 6 slots | All but 2 slots at 64K to 1M context, on the big GPU | Runs its own 2 slots of 128K |

Agentic presets are five agents (3 × 256K + 2 × 128K) and one slot of 1M.

From 4 slots on, each GPU runs a Strata engine of its own and both share one copy of the experts in RAM. `strata_split.py` starts them and sends each request to a GPU it fits: prompts over about 114K tokens always go to the big one. A long chat waits for the GPU that already holds it, because re-reading it on the other one takes minutes. When the big GPU is busy, a request that is quick to read there (roughly under 7,000 new tokens) goes to the small one instead; `replica_load_tokens` in `write_agentic_config` sets how eagerly. It wraps Strata's own router from outside, so updating Strata does not undo it. The 3060's context has its own slider in Strata's settings and in the layout editor; `SPLIT_FROM`, `SMALL_SLOTS` and the default `SMALL_CTX` are in `strata_meter.py`.

What we learned about memory with 512K × 5 (measured December 2026, engine 0.1.83):

- **Each Strata engine reserves one context more than its slots.** With `--kv q4_0` a 400K context takes 2.20 GiB and a 256K one 1.41 GiB, so 3 × 400K + 2 × 256K takes 4 × 2.20 + 3 × 1.41 = 13.0 GiB of RAM, and 3 × 256K + 2 × 128K takes 7.7 GiB.
- **Leave RAM for the model file.** The larger `k8v4` format (23.9 GiB) worked at first, then fell to about 20 tok/s: Linux had no room left to cache the 19.6 GB model file, so Strata kept re-reading it from disk.
- **A second GPU as Strata's helper saves RAM, not time.** Measured with five clients at 512K: 4070 + 3060 helper 100 tok/s with 22 GB of RAM left; 4070 alone 123 tok/s with 9 GB left; one engine per GPU 152 tok/s, but with 512K on both cards under 3 GB was left. Smaller contexts fix that: 3 × 400K + 2 × 256K left at least 6.6 GB in a short test.
- **The small card only helps if your prompts fit it.** Pick `SMALL_CTX` from your agents' real prompt sizes: once they grew past about 114K tokens, all the work went to the big card and the 3060 sat mostly idle.
- **Keep about 2 GB of VRAM in reserve** (`--vram-reserve-mib 2048` in the run config). With 1 GB, the 4070 fell to 4 MiB free under load.
- **Idle chats are capped at 4 GiB** of RAM. Strata's own default let them reach 10.6 GiB.
- **Don't use `--remote-expert-opt`.** On engine 0.1.76 it garbled tool calls and dropped words.

## Where things are kept

| Path | What |
|---|---|
| `~/.config/ai-hub/models.json` | Model library and hub ports |
| `~/.config/ai-hub/placement.json` | Which device each model uses, and whether it starts with the hub |
| `~/.config/ai-hub/layouts.json`, `settings.json` | Saved layouts and settings |
| `~/.local/state/strata-meter/` | Keys, token counts, prices and logs |

## Code

| File | What |
|---|---|
| `strata_meter.py` | The server: proxy, keys, token counts, dashboard API, Strata modes |
| `hub.py` | Model library, devices, ports, layouts, monitor and crash watch |
| `bench.py` | Benchmarks |
| `term.py`, `term.bashrc` | The Live engine tab's terminals |
| `vendor/` | [xterm.js](https://xtermjs.org) 5.5.0 (MIT), the terminal in the page |
| `meter.html` | The dashboard: one file, no build step |
| `meter-window/` | Small Rust window for the dashboard |
| `strata-meter.service` | Example systemd user service |
| `aegis-engine.sh`, `strata-desktop.sh` | Desktop launchers for the two modes |
| `strata_split.py` | Starts Strata with one engine per GPU and sends each request where it fits |
| `test_strata_meter.py`, `test_strata_split.py` | Tests (the second runs from Strata's `terminal/` folder, with Strata's Python) |

Run the tests:

```bash
uv run --with pytest --with httpx --with starlette --with uvicorn --with psutil python -m pytest -q test_strata_meter.py
```

Changes to `meter.html` show up on reload. Python changes need `systemctl --user restart strata-meter`, which cuts off requests in progress but leaves the models running.

## Using it on another PC

- **GPUs:** the names `4070` and `3060` are used throughout the code and dashboard. With other cards, change `DEFAULT` in `hub.py` (names and UUIDs from `nvidia-smi -L`) and search for those two names in `hub.py`, `strata_meter.py` and `meter.html`.
- **Models:** the starting library lists models by file path. Edit `~/.config/ai-hub/models.json`, or remove them and use **Scan folders** in the Models tab.
- **Services:** models marked `systemd` need their own user services, which are not in this repo.

## License

[MIT](LICENSE). Strata, llama.cpp and the models have their own licenses.
