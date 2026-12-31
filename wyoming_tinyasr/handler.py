"""Wyoming protocol AsyncEventHandler for TinyASR."""

from __future__ import annotations

import asyncio
import logging
import math
from typing import Any

import numpy as np
from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.event import Event
from wyoming.info import Describe, Info
from wyoming.server import AsyncEventHandler

from .audio import TARGET_SAMPLE_RATE, pcm_to_float32_16k
from .engine import AUTO_LANGUAGE, TinyASREngine, TinyASRError, TinyASRResult

_LOGGER = logging.getLogger(__name__)

DEFAULT_MAX_AUDIO_SECONDS = 300.0
DEFAULT_MAX_AUDIO_BYTES = 64 * 1024 * 1024  # 64 MiB hard cap per connection
DEFAULT_MAX_SEGMENTS = 64
DEFAULT_MAX_CONCURRENT_TRANSCRIPTIONS = 4

MIN_SAMPLE_RATE = 4000
MAX_SAMPLE_RATE = 192000
VALID_SAMPLE_WIDTHS = (1, 2, 3, 4)
MAX_CHANNELS = 8
_MAX_HINT_CHARS = 4096


def _is_valid_format(rate: int, width: int, channels: int) -> bool:
    return (
        MIN_SAMPLE_RATE <= rate <= MAX_SAMPLE_RATE
        and width in VALID_SAMPLE_WIDTHS
        and 1 <= channels <= MAX_CHANNELS
    )


def _sanitize_context_hint(value: Any, *, max_len: int = _MAX_HINT_CHARS) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        cleaned = value.replace("\x00", "").strip()
        return cleaned[:max_len] if cleaned else None
    if isinstance(value, (list, tuple)):
        parts: list[str] = []
        total = 0
        for item in value:
            if not isinstance(item, str):
                continue
            s = item.replace("\x00", "").strip()
            if not s:
                continue
            parts.append(s)
            total += len(s) + 2
            if total >= max_len:
                break
        if not parts:
            return None
        return ", ".join(parts)[:max_len]
    return None


class TinyASREventHandler(AsyncEventHandler):
    """Handles Wyoming ASR events for a single client connection."""

    def __init__(
        self,
        wyoming_info: Info,
        engine: TinyASREngine,
        *args: Any,
        initial_prompt: str | None = None,
        max_audio_seconds: float = DEFAULT_MAX_AUDIO_SECONDS,
        max_audio_bytes: int = DEFAULT_MAX_AUDIO_BYTES,
        max_segments: int = DEFAULT_MAX_SEGMENTS,
        concurrency_semaphore: asyncio.Semaphore | None = None,
        keep_open_after_stop: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.wyoming_info_event = wyoming_info.event()
        self.engine = engine
        self.initial_prompt = _sanitize_context_hint(initial_prompt)

        max_sec = float(max_audio_seconds)
        if not math.isfinite(max_sec) or max_sec <= 0.0:
            raise ValueError(f"max_audio_seconds must be a finite positive number (got {max_sec})")
        self.max_audio_seconds = max(0.1, max_sec)
        self.max_audio_bytes = max(1024, int(max_audio_bytes))
        self.max_segments = max(1, int(max_segments))
        self._semaphore = concurrency_semaphore
        self.keep_open_after_stop = bool(keep_open_after_stop)

        self._language: str | None = None
        self._context_names: str | None = None
        self._context_terms: str | None = None
        self._rate: int = TARGET_SAMPLE_RATE
        self._width: int = 2
        self._channels: int = 1
        self._pcm_buf = bytearray()
        self._raw_segments: list[tuple[bytes, int, int, int]] = []
        self._total_audio_seconds: float = 0.0
        self._total_audio_bytes: int = 0
        self._limit_exceeded: bool = False
        self._got_audio: bool = False

    def _stash_pcm_segment(self) -> None:
        """Move current contiguous-format PCM buffer into raw segments list."""
        if not self._pcm_buf:
            return
        self._raw_segments.append(
            (bytes(self._pcm_buf), self._rate, self._width, self._channels)
        )
        self._pcm_buf.clear()

    async def handle_event(self, event: Event) -> bool:
        if Describe.is_type(event.type):
            await self.write_event(self.wyoming_info_event)
            _LOGGER.debug("Sent Wyoming Info")
            return True

        if Transcribe.is_type(event.type):
            transcribe = Transcribe.from_event(event)
            lang_raw = transcribe.language if isinstance(transcribe.language, str) else ""
            self._language = lang_raw.strip() or None

            if transcribe.name and transcribe.name != self.engine.model_name:
                _LOGGER.debug(
                    "Client requested model '%s'; using loaded model '%s'",
                    transcribe.name,
                    self.engine.model_name,
                )

            names = getattr(transcribe, "transcript_names", None)
            terms = getattr(transcribe, "transcript_terms", None)
            self._context_names = _sanitize_context_hint(names)
            self._context_terms = _sanitize_context_hint(terms)

            _LOGGER.debug(
                "Transcribe requested (language=%s)",
                self._language if self._language is not None else "<default>",
            )
            return True

        if AudioStart.is_type(event.type):
            audio_start = AudioStart.from_event(event)
            self._pcm_buf.clear()
            self._raw_segments.clear()
            self._total_audio_seconds = 0.0
            self._total_audio_bytes = 0
            self._limit_exceeded = False
            self._got_audio = False

            if _is_valid_format(audio_start.rate, audio_start.width, audio_start.channels):
                self._rate = audio_start.rate
                self._width = audio_start.width
                self._channels = audio_start.channels
            else:
                _LOGGER.warning(
                    "AudioStart has unsupported format (rate=%s width=%s channels=%s); "
                    "keeping %dHz/%dB/%dch until valid AudioChunk",
                    audio_start.rate,
                    audio_start.width,
                    audio_start.channels,
                    self._rate,
                    self._width,
                    self._channels,
                )
            _LOGGER.debug(
                "AudioStart: rate=%d width=%d channels=%d",
                self._rate,
                self._width,
                self._channels,
            )
            return True

        if AudioChunk.is_type(event.type):
            chunk = AudioChunk.from_event(event)
            self._got_audio = True
            if not chunk.audio or self._limit_exceeded:
                return True

            rate = chunk.rate or self._rate
            width = chunk.width or self._width
            channels = chunk.channels or self._channels
            if not _is_valid_format(rate, width, channels):
                _LOGGER.warning(
                    "Ignoring AudioChunk with unsupported format: rate=%s width=%s channels=%s",
                    rate,
                    width,
                    channels,
                )
                return True

            if (rate, width, channels) != (self._rate, self._width, self._channels):
                if len(self._raw_segments) + (1 if self._pcm_buf else 0) >= self.max_segments:
                    self._limit_exceeded = True
                    _LOGGER.warning(
                        "Max format segment count (%d) reached; ignoring further chunks",
                        self.max_segments,
                    )
                    return True
                self._stash_pcm_segment()
                self._rate, self._width, self._channels = rate, width, channels

            frame_bytes = width * channels
            bytes_per_sec = rate * frame_bytes
            chunk_len = len(chunk.audio)
            chunk_sec = chunk_len / float(bytes_per_sec)
            remaining_sec = self.max_audio_seconds - self._total_audio_seconds
            remaining_bytes = self.max_audio_bytes - self._total_audio_bytes

            if remaining_sec <= 0.0 or remaining_bytes <= 0:
                self._limit_exceeded = True
                _LOGGER.warning(
                    "Audio buffer limit (%.1fs / %d bytes) reached; ignoring further chunks",
                    self.max_audio_seconds,
                    self.max_audio_bytes,
                )
                return True

            max_keep_bytes = min(remaining_bytes, int(remaining_sec * rate) * frame_bytes)
            if chunk_len > max_keep_bytes:
                keep_bytes = max_keep_bytes - (max_keep_bytes % frame_bytes)
                if keep_bytes > 0:
                    self._pcm_buf.extend(chunk.audio[:keep_bytes])
                    self._total_audio_bytes += keep_bytes
                    self._total_audio_seconds += keep_bytes / float(bytes_per_sec)
                self._limit_exceeded = True
                _LOGGER.warning(
                    "Audio buffer limit (%.1fs / %d bytes) reached; truncating incoming stream",
                    self.max_audio_seconds,
                    self.max_audio_bytes,
                )
            else:
                self._pcm_buf.extend(chunk.audio)
                self._total_audio_bytes += chunk_len
                self._total_audio_seconds += chunk_sec

            return True

        if AudioStop.is_type(event.type):
            _LOGGER.debug(
                "AudioStop received (%.2fs, %d bytes across %d segment(s))",
                self._total_audio_seconds,
                self._total_audio_bytes,
                len(self._raw_segments) + (1 if self._pcm_buf else 0),
            )
            await self._finish_utterance()
            self._reset()
            return self.keep_open_after_stop

        _LOGGER.debug("Ignoring unsupported event type: %s", event.type)
        return True

    async def disconnect(self) -> None:
        """Ensure buffered audio is released immediately if client disconnects mid-stream."""
        self._reset()

    def _decode_and_transcribe(
        self,
        raw_segments: list[tuple[bytes, int, int, int]],
        requested_lang: str | None,
        context_title: str | None,
        context_description: str | None,
        context_caption: str | None,
    ) -> TinyASRResult:
        """Worker executed off the event loop: decodes, resamples, and transcribes."""
        decoded: list[np.ndarray] = []
        for pcm, rate, width, channels in raw_segments:
            arr = pcm_to_float32_16k(pcm, rate=rate, width=width, channels=channels)
            if arr.size > 0:
                decoded.append(arr)

        if not decoded:
            return TinyASRResult(
                text="",
                language=self.engine.default_language or self.engine.languages[0],
                language_probability=0.0,
            )

        audio = decoded[0] if len(decoded) == 1 else np.concatenate(decoded)
        return self.engine.transcribe(
            audio,
            requested_lang,
            context_title=context_title,
            context_description=context_description,
            context_caption=context_caption,
        )

    async def _finish_utterance(self) -> None:
        self._stash_pcm_segment()
        if not self._got_audio or not self._raw_segments:
            await self.write_event(Transcript(text="").event())
            return

        requested_lang = self._language
        if requested_lang is not None and requested_lang.lower() != AUTO_LANGUAGE:
            try:
                requested_lang = self.engine.resolve_language(requested_lang)
            except TinyASRError:
                if self.engine.has_lid:
                    _LOGGER.warning(
                        "Requested language '%s' is not in model %s (%s); "
                        "falling back to TinyLID auto-detection",
                        requested_lang,
                        self.engine.model_name,
                        ", ".join(self.engine.languages),
                    )
                    requested_lang = AUTO_LANGUAGE
                else:
                    fallback = self.engine.default_language or self.engine.languages[0]
                    _LOGGER.warning(
                        "Requested language '%s' is not in model %s (%s); "
                        "TinyLID unavailable, falling back to '%s'",
                        requested_lang,
                        self.engine.model_name,
                        ", ".join(self.engine.languages),
                        fallback,
                    )
                    requested_lang = None

        if self._context_terms and self.initial_prompt:
            context_description: str | None = self._context_terms
            context_caption: str | None = self.initial_prompt
        else:
            context_description = self._context_terms or self.initial_prompt
            context_caption = None

        raw_segments = list(self._raw_segments)
        try:
            if self._semaphore is not None:
                async with self._semaphore:
                    result = await asyncio.to_thread(
                        self._decode_and_transcribe,
                        raw_segments,
                        requested_lang,
                        self._context_names,
                        context_description,
                        context_caption,
                    )
            else:
                result = await asyncio.to_thread(
                    self._decode_and_transcribe,
                    raw_segments,
                    requested_lang,
                    self._context_names,
                    context_description,
                    context_caption,
                )
        except (ValueError, TinyASRError) as exc:
            _LOGGER.error("Transcription failed: %s", exc)
            await self.write_event(Transcript(text="").event())
            return

        _LOGGER.info(
            "Transcript [%s, %.2fs audio in %.0fms, RTF=%.3f, chars=%d]",
            result.language,
            result.duration_s,
            result.elapsed_s * 1000.0,
            result.rtf,
            len(result.text),
        )
        _LOGGER.debug("Transcript text [%s]: %s", result.language, result.text)
        await self.write_event(
            Transcript(text=result.text, language=result.language).event()
        )

    def _reset(self) -> None:
        self._pcm_buf.clear()
        self._raw_segments.clear()
        self._total_audio_seconds = 0.0
        self._total_audio_bytes = 0
        self._limit_exceeded = False
        self._got_audio = False
        self._language = None
        self._context_names = None
        self._context_terms = None
