"""Real TCP end-to-end tests using AsyncTcpClient against a live wyoming-tinyasr process."""

from __future__ import annotations

import asyncio
import socket
import sys
import time
import wave
from pathlib import Path

import pytest
from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioStart, AudioStop, wav_to_chunks
from wyoming.client import AsyncTcpClient
from wyoming.info import Describe, Info

_FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
_RU_WAV = _FIXTURES_DIR / "ru_sample.wav"
_EN_WAV = _FIXTURES_DIR / "en_sample.wav"


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _read_rss_kb(pid: int) -> int:
    status = Path(f"/proc/{pid}/status").read_text(encoding="utf-8")
    for line in status.splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1])
    return 0


async def _wait_for_port(
    proc: asyncio.subprocess.Process,
    host: str,
    port: int,
    timeout: float = 15.0,
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.returncode is not None:
            stderr = b""
            if proc.stderr is not None:
                stderr = await proc.stderr.read()
            raise RuntimeError(
                f"wyoming-tinyasr exited early with code {proc.returncode}: "
                f"{stderr.decode('utf-8', errors='replace')}"
            )
        try:
            reader, writer = await asyncio.open_connection(host, port)
            writer.close()
            await writer.wait_closed()
            return
        except OSError:
            await asyncio.sleep(0.05)
    raise TimeoutError(f"Server did not open {host}:{port} within {timeout}s")


async def _transcribe_wav_tcp(port: int, wav_path: Path) -> tuple[Transcript, float, float]:
    async with AsyncTcpClient("127.0.0.1", port) as client:
        await client.write_event(Transcribe(language="auto").event())
        with wave.open(str(wav_path), "rb") as wf:
            dur_s = wf.getnframes() / wf.getframerate()
            await client.write_event(
                AudioStart(
                    rate=wf.getframerate(),
                    width=wf.getsampwidth(),
                    channels=wf.getnchannels(),
                ).event()
            )
            for chunk in wav_to_chunks(wf, samples_per_chunk=1600):
                await client.write_event(chunk.event())
            t_stop = time.perf_counter()
            await client.write_event(AudioStop().event())

        event = await asyncio.wait_for(client.read_event(), timeout=15.0)
        latency_ms = (time.perf_counter() - t_stop) * 1000.0
        assert event is not None and Transcript.is_type(event.type)
        return Transcript.from_event(event), latency_ms, dur_s


@pytest.mark.native
@pytest.mark.asyncio
async def test_live_tcp_server_fixtures_disconnect_and_concurrency() -> None:
    assert _RU_WAV.is_file() and _EN_WAV.is_file()
    port = _free_tcp_port()
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "wyoming_tinyasr",
        "--uri",
        f"tcp://127.0.0.1:{port}",
        "--threads",
        "4",
        "--beam-size",
        "4",
        "--max-audio-seconds",
        "60",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )

    try:
        await _wait_for_port(proc, "127.0.0.1", port)

        # 1) Describe -> Info over real TCP
        async with AsyncTcpClient("127.0.0.1", port) as client:
            await client.write_event(Describe().event())
            event = await asyncio.wait_for(client.read_event(), timeout=5.0)
            assert event is not None and Info.is_type(event.type)
            info = Info.from_event(event)
            assert info.asr[0].name == "tinyasr"
            assert "ru" in info.asr[0].models[0].languages

        # 2) 3 seconds digital silence over real TCP -> empty transcript
        async with AsyncTcpClient("127.0.0.1", port) as client:
            await client.write_event(Transcribe(language="auto").event())
            await client.write_event(AudioStart(rate=16000, width=2, channels=1).event())
            silent_chunk = b"\x00\x00" * 1600
            for _ in range(30):
                await client.write_event(
                    AudioChunk(rate=16000, width=2, channels=1, audio=silent_chunk).event()
                )
            await client.write_event(AudioStop().event())
            event = await asyncio.wait_for(client.read_event(), timeout=10.0)
            assert event is not None and Transcript.is_type(event.type)
            assert Transcript.from_event(event).text == ""

        # 3) Abrupt client disconnect mid-stream must not break subsequent clients
        async with AsyncTcpClient("127.0.0.1", port) as client:
            await client.write_event(AudioStart(rate=16000, width=2, channels=1).event())
            await client.write_event(
                AudioChunk(rate=16000, width=2, channels=1, audio=b"\x00\x00" * 1600).event()
            )
            # drop without AudioStop

        # 4) Bundled Russian & English speech fixtures streamed over real TCP
        ru_tr, ru_ms, ru_dur = await _transcribe_wav_tcp(port, _RU_WAV)
        assert ru_tr.language == "ru"
        assert "погод" in ru_tr.text.lower()
        assert ru_ms < 2000.0 and (ru_ms / 1000.0) / ru_dur < 0.25

        en_tr, en_ms, en_dur = await _transcribe_wav_tcp(port, _EN_WAV)
        assert en_tr.language == "en"
        assert "light" in en_tr.text.lower()
        assert en_ms < 2000.0 and (en_ms / 1000.0) / en_dur < 0.25

        # 5) 4 concurrent TCP clients
        results = await asyncio.gather(
            _transcribe_wav_tcp(port, _RU_WAV),
            _transcribe_wav_tcp(port, _EN_WAV),
            _transcribe_wav_tcp(port, _RU_WAV),
            _transcribe_wav_tcp(port, _EN_WAV),
        )
        assert [r[0].language for r in results] == ["ru", "en", "ru", "en"]

        rss_mb = _read_rss_kb(proc.pid) / 1024.0
        assert 20.0 < rss_mb < 300.0
    finally:
        proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), timeout=5.0)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
