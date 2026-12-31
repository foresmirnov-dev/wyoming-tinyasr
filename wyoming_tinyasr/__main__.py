#!/usr/bin/env python3
"""Command-line entry point for the wyoming-tinyasr server."""

from __future__ import annotations

import argparse
import asyncio
import ipaddress
import logging
import math
import os
from collections.abc import Sequence
from functools import partial

from wyoming.info import AsrModel, AsrProgram, Attribution, Info
from wyoming.server import AsyncServer, AsyncStdioServer, AsyncTcpServer

from . import __version__
from .engine import AUTO_LANGUAGE, TinyASREngine
from .handler import (
    DEFAULT_MAX_AUDIO_BYTES,
    DEFAULT_MAX_AUDIO_SECONDS,
    DEFAULT_MAX_CONCURRENT_TRANSCRIPTIONS,
    TinyASREventHandler,
)

_LOGGER = logging.getLogger(__name__)


def _env_str(name: str, default: str | None = None) -> str | None:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip()


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid integer for {name}: {raw!r}") from exc


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid float for {name}: {raw!r}") from exc
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a finite positive number (got {raw!r})")
    return value


def resolve_zeroconf_host(host: str | None) -> str | None:
    """Validate bind host for wyoming.zeroconf (which requires IPv4 literal or None for LAN IP)."""
    if host is None:
        return None
    normalized = host.strip().lower()
    if normalized in ("", "0.0.0.0"):
        return None
    if normalized in ("localhost", "127.0.0.1", "::1", "::"):
        raise ValueError(
            f"--zeroconf cannot advertise loopback/IPv6-wildcard host '{host}'; "
            "bind to tcp://0.0.0.0:<port> or an explicit LAN IPv4 address"
        )
    try:
        addr = ipaddress.ip_address(normalized)
    except ValueError as exc:
        raise ValueError(
            f"--zeroconf requires an IPv4 address or 0.0.0.0 (got hostname '{host}')"
        ) from exc
    if addr.version != 4:
        raise ValueError(
            f"--zeroconf currently supports IPv4 addresses only (got IPv6 '{host}')"
        )
    if addr.is_loopback:
        raise ValueError(f"--zeroconf cannot advertise loopback address '{host}'")
    return str(addr)


def build_info(engine: TinyASREngine) -> Info:
    """Build Wyoming service metadata from the loaded TinyASR model."""
    return Info(
        asr=[
            AsrProgram(
                name="tinyasr",
                description=(
                    "Ultra-lightweight on-device speech recognition powered by "
                    "TinyASR + Silero VAD"
                ),
                attribution=Attribution(
                    name="TinyASR",
                    url="https://github.com/dkaraush/tinyasr",
                ),
                installed=True,
                version=__version__,
                models=[
                    AsrModel(
                        name=engine.model_name,
                        description=f"TinyASR int4 model ({', '.join(engine.languages)})",
                        attribution=Attribution(
                            name="TinyASR",
                            url="https://github.com/dkaraush/tinyasr",
                        ),
                        installed=True,
                        languages=list(engine.languages),
                        version=f"abi-{engine.abi_version}",
                    )
                ],
            )
        ],
    )


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wyoming-tinyasr",
        description=(
            "Wyoming protocol STT server for TinyASR "
            "(Home Assistant & linux-voice-assistant)"
        ),
    )
    parser.add_argument(
        "--uri",
        default=_env_str("WYOMING_TINYASR_URI", "tcp://127.0.0.1:10300"),
        help=(
            "Server URI: tcp://host:port, unix:///path/to/sock, or stdio:// "
            "(default: tcp://127.0.0.1:10300)"
        ),
    )
    parser.add_argument(
        "--model",
        default=_env_str("WYOMING_TINYASR_MODEL"),
        help="Path to .tzf model file or model name inside --model-dir (default: first *.tzf)",
    )
    parser.add_argument(
        "--model-dir",
        default=_env_str("TINYASR_MODEL_DIR"),
        help="Directory containing .tzf model, silero_vad.onnx, and optional tinylid.bin",
    )
    parser.add_argument(
        "--vad-path",
        default=_env_str("TINYASR_VAD_PATH"),
        help="Explicit path to silero_vad.onnx",
    )
    parser.add_argument(
        "--lid-path",
        default=_env_str("TINYASR_LID_PATH"),
        help="Explicit path to tinylid.bin (auto-loaded from --model-dir if present)",
    )
    parser.add_argument(
        "--para-path",
        default=_env_str("TINYASR_PARA_PATH"),
        help="Optional path to tinypar.tpar for paragraph/line-break formatting",
    )
    parser.add_argument(
        "--lib-path",
        default=_env_str("TINYASR_LIB"),
        help="Explicit path to libtinyasr.so.0",
    )
    parser.add_argument(
        "--language",
        default=_env_str("WYOMING_TINYASR_LANGUAGE", AUTO_LANGUAGE),
        help="Default language code (e.g. ru, en, uk) or 'auto' for TinyLID (default: auto)",
    )
    parser.add_argument(
        "--beam-size",
        type=int,
        default=None,
        help="Decoder beam width (0 = library default, 1 = greedy, 4 = balanced; default: 4)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Number of CPU threads for TinyASR/TinyLID (1..256; default: 4)",
    )
    parser.add_argument(
        "--initial-prompt",
        default=_env_str("WYOMING_TINYASR_INITIAL_PROMPT"),
        help="Optional domain/entity biasing text passed to TinyASR context biasing",
    )
    parser.add_argument(
        "--max-audio-seconds",
        type=float,
        default=None,
        help=(
            "Maximum buffered audio duration per utterance in seconds "
            f"(default: {DEFAULT_MAX_AUDIO_SECONDS})"
        ),
    )
    parser.add_argument(
        "--max-audio-bytes",
        type=int,
        default=None,
        help=(
            "Maximum raw PCM bytes buffered per utterance "
            f"(default: {DEFAULT_MAX_AUDIO_BYTES})"
        ),
    )
    parser.add_argument(
        "--zeroconf",
        nargs="?",
        const="tinyasr",
        help="Enable Zeroconf/mDNS discovery (requires tcp:// IPv4 URI and wyoming[zeroconf])",
    )
    parser.add_argument("--debug", action="store_true", help="Log DEBUG messages")
    parser.add_argument(
        "--log-format",
        default=logging.BASIC_FORMAT,
        help="Python logging format string",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=__version__,
        help="Print version and exit",
    )
    return parser


def _resolve_numeric_args(args: argparse.Namespace) -> None:
    if args.beam_size is None:
        args.beam_size = _env_int("WYOMING_TINYASR_BEAM_SIZE", 4)
    if args.threads is None:
        args.threads = _env_int("WYOMING_TINYASR_THREADS", 4)
    if args.max_audio_seconds is None:
        args.max_audio_seconds = _env_float(
            "WYOMING_TINYASR_MAX_AUDIO_SECONDS", DEFAULT_MAX_AUDIO_SECONDS
        )
    elif not math.isfinite(args.max_audio_seconds) or args.max_audio_seconds <= 0.0:
        raise ValueError(
            f"--max-audio-seconds must be a finite positive number (got {args.max_audio_seconds})"
        )
    if args.max_audio_bytes is None:
        args.max_audio_bytes = _env_int("WYOMING_TINYASR_MAX_AUDIO_BYTES", DEFAULT_MAX_AUDIO_BYTES)
    elif args.max_audio_bytes < 1024:
        raise ValueError(f"--max-audio-bytes must be >= 1024 (got {args.max_audio_bytes})")


async def main(argv: Sequence[str] | None = None) -> None:
    args = get_parser().parse_args(argv)
    _resolve_numeric_args(args)
    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format=args.log_format,
    )
    _LOGGER.debug("Arguments: %s", args)

    engine = TinyASREngine(
        model=args.model,
        model_dir=args.model_dir,
        vad_path=args.vad_path,
        lid_path=args.lid_path,
        para_path=args.para_path,
        lib_path=args.lib_path,
        threads=args.threads,
        beam_size=args.beam_size,
        default_language=args.language,
    )

    hass_zeroconf = None
    try:
        wyoming_info = build_info(engine)
        server = AsyncServer.from_uri(args.uri)

        if args.zeroconf:
            if not isinstance(server, AsyncTcpServer):
                raise ValueError("--zeroconf requires a tcp:// URI")

            zc_host = resolve_zeroconf_host(server.host)
            from wyoming.zeroconf import HomeAssistantZeroconf

            hass_zeroconf = HomeAssistantZeroconf(
                name=args.zeroconf, port=server.port, host=zc_host
            )
            await hass_zeroconf.register_server()
            _LOGGER.info(
                "Zeroconf discovery registered as '%s' (host=%s, port=%d)",
                args.zeroconf,
                hass_zeroconf.host,
                server.port,
            )

        sem = asyncio.Semaphore(DEFAULT_MAX_CONCURRENT_TRANSCRIPTIONS)
        keep_open = isinstance(server, AsyncStdioServer)
        _LOGGER.info(
            "Ready on %s (model=%s, languages=%s, lid=%s, threads=%d, beam=%d)",
            args.uri,
            engine.model_name,
            ",".join(engine.languages),
            engine.has_lid,
            engine.threads,
            engine.beam_size,
        )
        await server.run(
            partial(
                TinyASREventHandler,
                wyoming_info,
                engine,
                initial_prompt=args.initial_prompt,
                max_audio_seconds=args.max_audio_seconds,
                max_audio_bytes=args.max_audio_bytes,
                concurrency_semaphore=sem,
                keep_open_after_stop=keep_open,
            )
        )
    finally:
        if hass_zeroconf is not None:
            try:
                aiozc = getattr(hass_zeroconf, "_aiozc", None)
                if aiozc is not None:
                    await aiozc.async_close()
            except Exception as exc:
                _LOGGER.debug("Zeroconf cleanup skipped: %s", exc)
        engine.close()


def run() -> None:
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    run()
