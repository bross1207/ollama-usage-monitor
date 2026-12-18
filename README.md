# ollama-dash

A desktop dashboard for a local [Ollama](https://ollama.com) server, written
in Rust with [egui](https://github.com/emilk/egui). It shows which models are
loaded, how fast they generate, and what the machine is doing while they run.
![Ollama Dashboard](/assets/ollama-dash.png)

## Run

    cargo run --release

Ollama should be running. The dashboard finds it at `127.0.0.1:11434`, or at
`OLLAMA_HOST` if that is set. The first build takes a few minutes.

    cargo test

## Deploy to the Applications Folder

    bash scripts/bundle-macos.sh             # builds target/release/bundle/Ollama Dash.app
    bash scripts/bundle-macos.sh --install   # also copies it into /Applications

The result is a normal macOS app with its own icon: open it from Launchpad
or Spotlight, keep it in the Dock, or drag it to the Desktop. Run the script
again after changing the code to rebuild it. The icon lives in `assets/`
(`icon.png` is the 1024-pixel master, `icon.icns` is what macOS uses).

An app opened from Finder does not see variables set in your shell, so the
settings below only apply when you start it from a terminal.


## Seeing your own requests

Ollama does not report requests made by other programs, so the dashboard
includes a small proxy on `http://127.0.0.1:11435`. Send a program's requests
there instead of to port 11434 and they pass through unchanged while the
dashboard records speed and token counts.

    # the ollama command line
    OLLAMA_HOST=127.0.0.1:11435 ollama run qwen3.8:27b

    # Python, Node, curl, anything else: change the base URL
    http://127.0.0.1:11435        (instead of http://127.0.0.1:11434)

    # Claude Code running on a local model
    ANTHROPIC_BASE_URL=http://127.0.0.1:11435 ANTHROPIC_AUTH_TOKEN=ollama claude --model qwen3.8:27b

The proxy understands Ollama's own API (`/api/chat`, `/api/generate`), the
OpenAI-compatible API (`/v1/chat/completions`) and the Anthropic-compatible
API (`/v1/messages`). It listens only on this machine. Without the proxy you
still get everything except per-request numbers for other programs; the
Benchmark tab needs no setup.

## Tabs

- **Overview**: loaded models (memory, GPU/CPU split, context size, time
  until unload), requests in flight with a live rate, and three charts on a
  shared time axis: generation speed, memory, and GPU/CPU load.
- **Requests**: every request seen by the proxy or run as a benchmark, with
  speed, time to first token, tokens in and out, model load time and result,
  plus a per-model summary. History is kept between sessions.
- **Benchmark**: run a preset or your own prompt against any installed model
  and watch the rate live. A bar chart compares median speed per model. The
  "Long prompt" preset measures how fast a model reads.
- **Models**: installed models with size, precision and capabilities, and
  Load / Unload buttons.

## Reading the numbers

- **Speed** is output tokens per second. It comes from Ollama's own timings
  when the response includes them. A leading `~` means it was estimated
  from token counts and wall-clock time.
- **First token** is how long you waited before text started arriving. It
  includes model loading and prompt reading.
- **Prompt speed** is how fast the model read the prompt. Tokens in square
  brackets were reused from Ollama's cache.
- **100% GPU** on a loaded model is what you want. Any CPU share means the
  model did not fit in GPU memory and will run much slower.
- **Memory** uses binary units (GiB), so a 48 GB Mac reads as 48 GiB.
  Ollama's own tools use decimal GB and show the same model about 7% larger.
- **GPU load** comes from the operating system where it reports one.
- **Ollama's process memory is not charted**, because on Apple silicon it can
  leave out memory held by the GPU. The "Loaded models" line uses the figure
  Ollama itself reports.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `OLLAMA_HOST` | `127.0.0.1:11434` | Where Ollama is. |
| `OLLAMA_DASH_PROXY_PORT` | `11435` | Proxy port, or `off` to disable it. |
| `OLLAMA_DASH_HISTORY` | platform data folder | File for saved requests. |

## Layout

| File | What it does |
|---|---|
| `src/main.rs` | Reads settings, opens the window. |
| `src/app.rs` | The egui UI: four tabs and the charts. |
| `src/ollama.rs` | Ollama API types and a small blocking client. |
| `src/metrics.rs` | Reads speed and token counts out of a response stream. |
| `src/proxy.rs` | The pass-through proxy. |
| `src/sysmon.rs` | CPU, memory, GPU and Ollama process sampling. |
| `src/worker.rs` | Background threads: poller, benchmark, load/unload. |
| `src/history.rs` | Saved requests, one JSON object per line. |
| `tools/mock_ollama.py` | A fake Ollama for working on the dashboard without a model. |

## Ideas to extend

- Power draw and temperature (needs a macOS-specific data source)
- Alerts when speed drops or a model spills onto the CPU
- Export requests to CSV, or emit them as Runboard events
- Per-application labels for proxied requests
