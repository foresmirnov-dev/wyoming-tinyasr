"""Pure-unit CLI, environment variable, and Zeroconf validation tests."""

from __future__ import annotations

import shutil
import subprocess
import sys

import pytest

from wyoming_tinyasr import __version__
from wyoming_tinyasr.__main__ import _resolve_numeric_args, get_parser, resolve_zeroconf_host


def test_cli_help_and_version_module() -> None:
    help_proc = subprocess.run(
        [sys.executable, "-m", "wyoming_tinyasr", "--help"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "wyoming-tinyasr" in help_proc.stdout
    assert "--max-audio-bytes" in help_proc.stdout
    assert "--zeroconf" in help_proc.stdout

    ver_proc = subprocess.run(
        [sys.executable, "-m", "wyoming_tinyasr", "--version"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert ver_proc.stdout.strip() == __version__


def test_console_script_entry_point() -> None:
    exe = shutil.which("wyoming-tinyasr")
    if exe is None:
        from pathlib import Path

        exe = str(Path(sys.executable).parent / "wyoming-tinyasr")
    proc = subprocess.run([exe, "--version"], check=True, capture_output=True, text=True)
    assert proc.stdout.strip() == __version__


def test_empty_env_vars_fall_back_to_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "WYOMING_TINYASR_BEAM_SIZE",
        "WYOMING_TINYASR_THREADS",
        "WYOMING_TINYASR_MAX_AUDIO_SECONDS",
        "WYOMING_TINYASR_MAX_AUDIO_BYTES",
        "WYOMING_TINYASR_URI",
        "WYOMING_TINYASR_LANGUAGE",
    ):
        monkeypatch.setenv(key, "   ")

    args = get_parser().parse_args([])
    _resolve_numeric_args(args)
    assert args.uri == "tcp://127.0.0.1:10300"
    assert args.language == "auto"
    assert args.beam_size == 4
    assert args.threads == 4
    assert args.max_audio_seconds == 300.0
    assert args.max_audio_bytes == 64 * 1024 * 1024


@pytest.mark.parametrize("bad_val", ["inf", "-inf", "nan", "0", "-5"])
def test_invalid_max_audio_seconds_rejected(bad_val: str) -> None:
    args = get_parser().parse_args([f"--max-audio-seconds={bad_val}"])
    with pytest.raises(ValueError, match="max-audio-seconds"):
        _resolve_numeric_args(args)


def test_invalid_max_audio_bytes_and_env_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    args = get_parser().parse_args(["--max-audio-bytes", "512"])
    with pytest.raises(ValueError, match="max-audio-bytes"):
        _resolve_numeric_args(args)

    monkeypatch.setenv("WYOMING_TINYASR_THREADS", "not-an-int")
    args2 = get_parser().parse_args([])
    with pytest.raises(ValueError, match="WYOMING_TINYASR_THREADS"):
        _resolve_numeric_args(args2)

    monkeypatch.delenv("WYOMING_TINYASR_THREADS")
    monkeypatch.setenv("WYOMING_TINYASR_MAX_AUDIO_SECONDS", "inf")
    args3 = get_parser().parse_args([])
    with pytest.raises(ValueError, match="WYOMING_TINYASR_MAX_AUDIO_SECONDS"):
        _resolve_numeric_args(args3)


def test_resolve_zeroconf_host_validation() -> None:
    assert resolve_zeroconf_host(None) is None
    assert resolve_zeroconf_host("") is None
    assert resolve_zeroconf_host("0.0.0.0") is None
    assert resolve_zeroconf_host("192.168.1.50") == "192.168.1.50"

    for invalid in (
        "localhost",
        "LOCALHOST",
        "127.0.0.1",
        "127.0.1.1",
        "::1",
        "::",
        "fe80::1",
        "myhost.local",
    ):
        with pytest.raises(ValueError, match="--zeroconf"):
            resolve_zeroconf_host(invalid)
