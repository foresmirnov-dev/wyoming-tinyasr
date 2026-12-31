"""Unit and native tests for Wyoming protocol events, DoS caps, logging, and error handling."""

from __future__ import annotations

import logging
import wave
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioStart, AudioStop, wav_to_chunks
from wyoming.event import Event
from wyoming.info import Describe, Info

from wyoming_tinyasr.__main__ import build_info
from wyoming_tinyasr.engine import TinyASREngine, TinyASRError, TinyASRResult
from wyoming_tinyasr.handler import TinyASREventHandler

_FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
_RU_WAV = _FIXTURES_DIR / "ru_sample.wav"


class _FakeEngine:
    """Minimal in-memory fake engine for pure-unit Wyoming protocol tests."""

    def __init__(
        self,
        *,
        languages: tuple[str, ...] = ("en", "ru", "uk"),
        default_language: str | None = None,
        has_lid: bool = True,
    ) -> None:
        self.model_name = "en-ru-uk"
        self.abi_version = 10
        self.languages = languages
        self.default_language = default_language
        self.has_lid = has_lid
        self.calls: list[dict[str, Any]] = []

    def resolve_language(self, language: str | None) -> str:
        cleaned = (language or "").strip().lower()
        if not cleaned or cleaned == "auto":
            return self.default_language or self.languages[0]
        base = cleaned.replace("_", "-").split("-")[0]
        for code in self.languages:
            if code.lower() == cleaned or code.lower() == base:
                return code
        raise TinyASRError(f"Unsupported language '{language}'")

    def transcribe(
        self,
        pcm_f32_16k,
        language: str | None = None,
        **kwargs: Any,
    ) -> TinyASRResult:
        self.calls.append({"samples": len(pcm_f32_16k), "language": language, **kwargs})
        return TinyASRResult(
            text="secret transcript phrase",
            language=language if language and language != "auto" else "ru",
            duration_s=len(pcm_f32_16k) / 16000.0,
            elapsed_s=0.01,
        )


class _RecordingHandler(TinyASREventHandler):
    """In-memory subclass capturing emitted Wyoming events without sockets."""

    def __init__(
        self,
        wyoming_info: Info,
        engine: Any,
        *,
        initial_prompt: str | None = None,
        max_audio_seconds: float = 300.0,
        max_audio_bytes: int = 64 * 1024 * 1024,
        max_segments: int = 64,
        keep_open_after_stop: bool = False,
    ) -> None:
        super().__init__(
            wyoming_info,
            engine,
            reader=None,
            writer=None,
            initial_prompt=initial_prompt,
            max_audio_seconds=max_audio_seconds,
            max_audio_bytes=max_audio_bytes,
            max_segments=max_segments,
            keep_open_after_stop=keep_open_after_stop,
        )
        self.sent_events: list[Event] = []

    async def write_event(self, event: Event) -> None:
        self.sent_events.append(event)


# ---------------------------------------------------------------------------
# Pure unit tests (no native library or model files required)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_describe_returns_asr_info() -> None:
    eng = _FakeEngine()
    handler = _RecordingHandler(build_info(eng), eng)
    keep_open = await handler.handle_event(Describe().event())
    assert keep_open is True
    assert len(handler.sent_events) == 1
    info = Info.from_event(handler.sent_events[0])
    assert info.asr[0].name == "tinyasr"
    assert info.asr[0].installed is True
    assert "ru" in info.asr[0].models[0].languages
    assert "en" in info.asr[0].models[0].languages


@pytest.mark.asyncio
async def test_empty_audio_stop_and_keep_open_after_stop() -> None:
    eng = _FakeEngine()
    handler = _RecordingHandler(build_info(eng), eng, keep_open_after_stop=True)
    await handler.handle_event(AudioStart(rate=16000, width=2, channels=1).event())
    keep_open = await handler.handle_event(AudioStop().event())
    assert keep_open is True
    assert eng.calls == []
    assert Transcript.from_event(handler.sent_events[0]).text == ""


@pytest.mark.asyncio
async def test_dos_caps_seconds_bytes_and_segments() -> None:
    eng = _FakeEngine()
    # 1) max_audio_seconds cap
    handler = _RecordingHandler(build_info(eng), eng, max_audio_seconds=0.5)
    await handler.handle_event(AudioStart(rate=16000, width=2, channels=1).event())
    one_sec = b"\x00\x00" * 16000
    for _ in range(5):
        await handler.handle_event(
            AudioChunk(rate=16000, width=2, channels=1, audio=one_sec).event()
        )
    assert len(handler._pcm_buf) == 16000
    assert handler._limit_exceeded is True
    await handler.disconnect()
    assert len(handler._pcm_buf) == 0
    assert len(handler._raw_segments) == 0

    # 2) max_audio_bytes cap
    handler_b = _RecordingHandler(
        build_info(eng), eng, max_audio_seconds=300.0, max_audio_bytes=4096
    )
    await handler_b.handle_event(AudioStart(rate=16000, width=2, channels=1).event())
    for _ in range(4):
        await handler_b.handle_event(
            AudioChunk(rate=16000, width=2, channels=1, audio=b"\x00\x00" * 1600).event()
        )
    assert handler_b._total_audio_bytes == 4096
    assert handler_b._limit_exceeded is True

    # 3) max_segments cap when format changes repeatedly
    handler_s = _RecordingHandler(build_info(eng), eng, max_segments=3)
    await handler_s.handle_event(AudioStart(rate=16000, width=2, channels=1).event())
    for idx in range(6):
        rate = 16000 if idx % 2 == 0 else 8000
        await handler_s.handle_event(
            AudioChunk(rate=rate, width=2, channels=1, audio=b"\x00\x00" * 160).event()
        )
    assert handler_s._limit_exceeded is True
    assert len(handler_s._raw_segments) + (1 if handler_s._pcm_buf else 0) <= 3


@pytest.mark.asyncio
async def test_invalid_format_chunks_ignored_and_whitespace_language_normalized() -> None:
    eng = _FakeEngine(default_language="ru")
    handler = _RecordingHandler(build_info(eng), eng)
    await handler.handle_event(Transcribe(language="   ").event())
    assert handler._language is None

    # Bad AudioStart format keeps safe default; bad AudioChunk ignored
    chunk_ok = AudioChunk(rate=16000, width=2, channels=1, audio=b"\x00\x00" * 1600).event()
    await handler.handle_event(AudioStart(rate=100, width=5, channels=99).event())
    await handler.handle_event(
        AudioChunk(rate=100, width=5, channels=99, audio=b"\x00" * 50).event()
    )
    await handler.handle_event(chunk_ok)
    await handler.handle_event(AudioStop().event())
    assert len(eng.calls) == 1
    assert eng.calls[0]["samples"] == 1600
    assert eng.calls[0]["language"] is None


@pytest.mark.asyncio
async def test_context_hints_sanitized_and_initial_prompt_preserved() -> None:
    eng = _FakeEngine()
    handler = _RecordingHandler(build_info(eng), eng, initial_prompt="smart\x00 home")
    ev = Transcribe(language="ru").event()
    ev.data["transcript_names"] = ["Living\x00Room Lamp", 123, "  "]
    ev.data["transcript_terms"] = ["zigbee", "thermostat"]
    await handler.handle_event(ev)
    await handler.handle_event(AudioStart(rate=16000, width=2, channels=1).event())
    await handler.handle_event(
        AudioChunk(rate=16000, width=2, channels=1, audio=b"\x00\x00" * 1600).event()
    )
    await handler.handle_event(AudioStop().event())

    call = eng.calls[0]
    assert call["context_title"] == "LivingRoom Lamp"
    assert call["context_description"] == "zigbee, thermostat"
    assert call["context_caption"] == "smart home"


@pytest.mark.asyncio
async def test_explicit_auto_unsupported_language_and_info_log_privacy(
    caplog: pytest.LogCaptureFixture,
) -> None:
    eng = _FakeEngine(default_language="ru", has_lid=True)
    handler = _RecordingHandler(build_info(eng), eng)
    chunk_ok = AudioChunk(rate=16000, width=2, channels=1, audio=b"\x00\x00" * 1600).event()
    await handler.handle_event(Transcribe(language="auto").event())
    await handler.handle_event(AudioStart(rate=16000, width=2, channels=1).event())
    await handler.handle_event(chunk_ok)

    with caplog.at_level(logging.INFO, logger="wyoming_tinyasr.handler"):
        await handler.handle_event(AudioStop().event())
    assert eng.calls[0]["language"] == "auto"
    assert "secret transcript phrase" not in caplog.text
    assert "chars=" in caplog.text

    # Unsupported language falls back to auto when TinyLID is present
    await handler.handle_event(Transcribe(language="zz-ZZ").event())
    await handler.handle_event(AudioStart(rate=16000, width=2, channels=1).event())
    await handler.handle_event(chunk_ok)
    await handler.handle_event(AudioStop().event())
    assert eng.calls[-1]["language"] == "auto"

    # Engine error emits empty transcript without crashing
    with mock.patch.object(eng, "transcribe", side_effect=TinyASRError("simulated failure")):
        await handler.handle_event(AudioStart(rate=16000, width=2, channels=1).event())
        await handler.handle_event(chunk_ok)
        await handler.handle_event(AudioStop().event())
    assert Transcript.from_event(handler.sent_events[-1]).text == ""


@pytest.mark.asyncio
async def test_max_audio_seconds_non_finite_rejected() -> None:
    eng = _FakeEngine()
    with pytest.raises(ValueError, match="finite positive"):
        _RecordingHandler(build_info(eng), eng, max_audio_seconds=float("inf"))


# ---------------------------------------------------------------------------
# Native protocol test (uses bundled speech fixture)
# ---------------------------------------------------------------------------


@pytest.mark.native
@pytest.mark.asyncio
async def test_real_wav_stream_via_protocol() -> None:
    assert _RU_WAV.is_file()
    with TinyASREngine(threads=4, beam_size=4) as engine:
        handler = _RecordingHandler(build_info(engine), engine)
        await handler.handle_event(Transcribe(language="auto").event())

        with wave.open(str(_RU_WAV), "rb") as wf:
            await handler.handle_event(
                AudioStart(
                    rate=wf.getframerate(),
                    width=wf.getsampwidth(),
                    channels=wf.getnchannels(),
                ).event()
            )
            for chunk in wav_to_chunks(wf, samples_per_chunk=1024):
                await handler.handle_event(chunk.event())

        await handler.handle_event(AudioStop().event())
        assert len(handler.sent_events) == 1
        transcript = Transcript.from_event(handler.sent_events[0])
        assert transcript.language == "ru"
        assert "погод" in transcript.text.lower()
