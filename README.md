# wyoming-tinyasr

Lightweight [Wyoming protocol](https://github.com/rhasspy/wyoming) speech-to-text server powered by **[TinyASR](https://github.com/dkaraush/tinyasr)** (`libtinyasr.so.0` + Silero VAD + TinyLID), compatible with **Home Assistant Assist** and **[OHF-Voice/linux-voice-assistant](https://github.com/OHF-Voice/linux-voice-assistant)**.

## Architecture

```text
Home Assistant / linux-voice-assistant
        │  Wyoming events (tcp://, unix://, stdio://)
        ▼
  wyoming-tinyasr (Python asyncio server)
        │  format validation · DoS caps · off-loop PCM decoding/resampling
        ▼
  libtinyasr.so.0 (native Rust staticlib linked as shared library, ctypes ABI v10)
        ├── TinyASR int4 acoustic/decoder model (<model>.tzf)
        ├── Silero VAD (silero_vad.onnx)
        └── TinyLID (tinylid.bin, optional)
```

Python handles only the Wyoming protocol, audio normalization, and lifecycle management; speech inference runs entirely in native Rust code inside `libtinyasr.so.0` (<1 ms binding overhead).

## Features

- **Low memory & fast CPU inference**: int4 quantized `en-ru-uk.tzf` (~37 MiB on disk, ~101–143 MiB RSS depending on workload) running well faster than real time on modern x86_64/ARM CPUs.
- **Silence gating**: integrated Silero VAD (`silero_vad.onnx`) + TinyLID prevents hallucinations on silence and pure tones.
- **Automatic language detection**: explicit language codes (`ru`, `en`, `uk`, or any language in your `.tzf` model) or automatic per-utterance detection via `tinylid.bin` (`--language auto` or `Transcribe(language="auto")`).
- **Automatic PCM conversion & resampling**: supports 8/16/24/32-bit little-endian PCM, mono/multi-channel, and arbitrary sample rates (4 kHz–192 kHz) with bounded FIR decimation and chunked FFT resampling off the event loop.
- **DoS-safe buffering**: finite duration cap (`--max-audio-seconds`), byte cap (`--max-audio-bytes`), format-segment cap (`64`), concurrency semaphore (`4`), format validation, path-traversal checks, and immediate cleanup on disconnect.
- **Context biasing**: forwards Wyoming `transcript_names` / `transcript_terms` alongside `--initial-prompt` to `tinyasr_file_set_context`.
- **Transports**: `tcp://`, `unix://`, `stdio://` (keeps connection open across multiple utterances), plus optional `--zeroconf` mDNS discovery.

## 1. Build `libtinyasr.so.0` (ABI v10)

Upstream [`dkaraush/tinyasr`](https://github.com/dkaraush/tinyasr) builds a static archive (`crate-type = ["rlib", "staticlib"]`), so link `libtinyasr.so.0` from `target/release/libtinyasr.a` with `--whole-archive`:

```bash
git clone https://github.com/dkaraush/tinyasr.git
cd tinyasr
git checkout c2e03f26442ab2e4b9e14c3919a85eede2f86d84
cargo build --release --features c-api

mkdir -p ~/.local/lib
gcc -shared \
  -Wl,--whole-archive target/release/libtinyasr.a -Wl,--no-whole-archive \
  -Wl,-soname,libtinyasr.so.0 \
  -o ~/.local/lib/libtinyasr.so.0 \
  -lm -lgcc_s -lc
ln -sf libtinyasr.so.0 ~/.local/lib/libtinyasr.so
```

`wyoming-tinyasr` searches `TINYASR_LIB` (or `--lib-path`), `~/.local/lib/`, `/usr/local/lib/`, `/usr/lib/`, and `ctypes.util.find_library("tinyasr")`.

## 2. Download Models

Download the official quantized model, Silero VAD, and optional TinyLID from Hugging Face into `~/.local/share/tinyasr`:

```bash
python3 scripts/download_models.py --model en-ru-uk --model-dir ~/.local/share/tinyasr
```

Useful flags:

- `--no-lid` — skip `tinylid.bin` (if you only use a fixed `--language`)
- `--with-para` — also download `tinypar.tpar` (optional paragraph/line-break formatting)
- `--force` — re-download existing files

`wyoming-tinyasr` searches `TINYASR_MODEL_DIR` (or `--model-dir`), `$XDG_DATA_HOME/tinyasr`, `/usr/local/share/tinyasr`, and `/usr/share/tinyasr`.

## 3. Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install .
```

For Zeroconf/mDNS auto-discovery in Home Assistant:

```bash
pip install ".[zeroconf]"
```

## Quick Start

```bash
wyoming-tinyasr \
  --uri tcp://127.0.0.1:10300 \
  --model-dir ~/.local/share/tinyasr \
  --language auto \
  --threads 4 \
  --beam-size 4 \
  --max-audio-seconds 300
```

For Home Assistant LAN auto-discovery (bind to `0.0.0.0` or an explicit LAN IPv4 address — loopback/hostnames/IPv6 wildcards are rejected by `--zeroconf`):

```bash
wyoming-tinyasr --uri tcp://0.0.0.0:10300 --zeroconf
```

## Docker & Docker Compose

A prebuilt image is published to GitHub Container Registry on every `main` commit and release tag:

```bash
docker pull ghcr.io/foresmirnov-dev/wyoming-tinyasr:latest
```

To build locally with Docker Compose:

1. Download models into `./data`:

```bash
python3 scripts/download_models.py --model-dir ./data
```

2. Build and start:

```bash
docker compose up -d --build
```

The multi-stage `Dockerfile` builds `libtinyasr.so.0` from the pinned `dkaraush/tinyasr` commit (`c2e03f26442ab2e4b9e14c3919a85eede2f86d84`), installs `wyoming-tinyasr[zeroconf]`, runs as non-root user `wyoming`, and exposes port `10300` with a TCP `HEALTHCHECK`.

For `--zeroconf` discovery from inside Docker, switch to `network_mode: host` and add `--zeroconf` to `command`.

## Connecting to Home Assistant & `linux-voice-assistant`

1. Start `wyoming-tinyasr` reachable from Home Assistant (port `10300`).
2. In Home Assistant: **Settings → Devices & Services → Add Integration → Wyoming Protocol** → enter host IP and port `10300` (or accept Zeroconf discovery).
3. In **Settings → Voice Assistants → Assist**, select **tinyasr** as the Speech-to-Text engine.
4. Any `OHF-Voice/linux-voice-assistant` satellite bound to that Assist pipeline automatically transcribes via `wyoming-tinyasr`.

## CLI Flags & Environment Variables

| CLI Flag | Environment Variable | Default | Description |
|---|---|---|---|
| `--uri` | `WYOMING_TINYASR_URI` | `tcp://127.0.0.1:10300` | `tcp://host:port`, `unix:///path`, or `stdio://` |
| `--model` | `WYOMING_TINYASR_MODEL` | first `*.tzf` | Model filename/stem inside `--model-dir` or absolute `.tzf` path |
| `--model-dir` | `TINYASR_MODEL_DIR` | auto-discovered | Directory with `.tzf`, `silero_vad.onnx`, optional `tinylid.bin` |
| `--vad-path` | `TINYASR_VAD_PATH` | `<model-dir>/silero_vad.onnx` | Explicit path to `silero_vad.onnx` |
| `--lid-path` | `TINYASR_LID_PATH` | `<model-dir>/tinylid.bin` | Explicit path to `tinylid.bin` |
| `--para-path` | `TINYASR_PARA_PATH` | none | Optional path to `tinypar.tpar` |
| `--lib-path` | `TINYASR_LIB` | auto-discovered | Explicit path to `libtinyasr.so.0` |
| `--language` | `WYOMING_TINYASR_LANGUAGE` | `auto` | Default language code or `auto` for TinyLID |
| `--beam-size` | `WYOMING_TINYASR_BEAM_SIZE` | `4` | Decoder beam width (`0` = library default, `1` = greedy) |
| `--threads` | `WYOMING_TINYASR_THREADS` | `4` | CPU threads for TinyASR/TinyLID (`1..256`) |
| `--initial-prompt` | `WYOMING_TINYASR_INITIAL_PROMPT` | none | Optional biasing text passed to `tinyasr_file_set_context` |
| `--max-audio-seconds` | `WYOMING_TINYASR_MAX_AUDIO_SECONDS` | `300.0` | Finite max buffered duration per utterance |
| `--max-audio-bytes` | `WYOMING_TINYASR_MAX_AUDIO_BYTES` | `67108864` (64 MiB) | Max raw PCM bytes buffered per utterance |
| `--zeroconf [NAME]` | — | disabled | Register mDNS service (requires IPv4 `tcp://` URI and `.[zeroconf]`) |
| `--debug` | — | `false` | Enable `DEBUG` logging (transcript text is logged only at `DEBUG`) |
| `--log-format` | — | `BASIC_FORMAT` | Python logging format string |
| `--version` | — | — | Print package version and exit |

## systemd Service

A hardened template unit is provided at [`contrib/wyoming-tinyasr.service`](contrib/wyoming-tinyasr.service):

```bash
mkdir -p ~/.config/systemd/user
cp contrib/wyoming-tinyasr.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now wyoming-tinyasr.service
```

Adjust `ExecStart` and `Environment=` paths to match your virtualenv and model directory.

## Security Note

- **No built-in authentication or TLS**: bind to `127.0.0.1` or a trusted LAN VLAN, or place the server behind a VPN/TLS tunnel when exposing across untrusted networks.
- **Privacy in logs**: transcript text is omitted from `INFO` logs (only language, duration, latency, RTF, and character count are logged). Set `--debug` only when troubleshooting.
- **Model files**: model buffers read into memory (`tinylid.bin`, `silero_vad.onnx`) must be regular files under 128 MiB; relative `--model` names cannot traverse outside `--model-dir`.

## Benchmarks (Illustrative)

Measured on a modern x86_64 laptop CPU (`--threads 4 --beam-size 4`, `en-ru-uk.tzf`, ABI v10):

| Metric | Result |
|---|---|
| Russian TTS sample (`3.02s`, `ru_sample.wav`) | `RTF ≈ 0.020` (~60 ms), `lang=ru` (`prob=0.957`) |
| English TTS sample (`3.50s`, `en_sample.wav`) | `RTF ≈ 0.014` (~49 ms), `lang=en` (`prob=0.885`) |
| Digital silence (`3.0s`) & pure tone (`2.0s`) | Empty transcript (0 hallucinations) |
| Typical server RSS (STT + VAD + LID) | ~100–145 MiB |

Actual speed and memory depend on CPU architecture, thread count, beam size, and utterance length.

## Limitations

- **Linux-first**: requires a built `libtinyasr.so.0` matching **ABI v10**.
- **Utterance-level (non-streaming) transcripts**: emits one `Transcript` event on `AudioStop` rather than partial hypotheses mid-speech.
- **Serialized native inference**: calls into a single `libtinyasr` instance are protected by a lock; up to 4 utterances queue concurrently via a semaphore before waiting.
- **Chunked non-integer resampling**: audio longer than 10 seconds at non-integer ratios (e.g. 44.1 kHz → 16 kHz) is FFT-resampled in independent 10-second chunks to bound memory, which can introduce slight boundary transients.
- **Language support** depends entirely on the `.tzf` model file loaded (e.g. `en-ru-uk.tzf` covers English, Russian, and Ukrainian).

## Running Tests

Install development dependencies:

```bash
pip install -e ".[dev]"
```

Run pure unit tests (no native library or model files required):

```bash
pytest -m "not native" -v
```

Run the full suite including real `libtinyasr.so.0` + TCP E2E tests using bundled speech fixtures (`tests/fixtures/ru_sample.wav`, `tests/fixtures/en_sample.wav`):

```bash
TINYASR_MODEL_DIR=~/.local/share/tinyasr pytest -v
```

Lint:

```bash
ruff check .
```

## Third-Party Licenses

- **wyoming-tinyasr** (this repository): [MIT](LICENSE)
- **TinyASR / `libtinyasr`**: Apache-2.0 (`https://github.com/dkaraush/tinyasr`)
- **Silero VAD**: MIT (`https://github.com/snakers4/silero-vad`)
- **Wyoming protocol (`wyoming`)**: MIT (`https://github.com/rhasspy/wyoming`)
