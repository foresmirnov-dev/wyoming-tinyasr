# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-31

### Added
- Initial release of `wyoming-tinyasr` supporting `tcp://`, `unix://`, and `stdio://` transports.
- Thread-safe `ctypes` wrapper around `libtinyasr.so.0` (ABI v10) with Silero VAD and optional TinyLID automatic language detection.
- PCM decoding (8/16/24/32-bit, mono/multi-channel) and anti-aliased resampling (bounded FIR decimation and chunked FFT resampling) off the asyncio event loop.
- DoS-safe buffering limits (`--max-audio-seconds`, `--max-audio-bytes`, format-segment cap, concurrency semaphore) and strict input/path validation.
- Context biasing support forwarding Wyoming `transcript_names` / `transcript_terms` alongside `--initial-prompt`.
- Multi-stage `Dockerfile`, `docker-compose.yml`, `scripts/download_models.py`, systemd unit template (`contrib/wyoming-tinyasr.service`), and GitHub Actions CI.
