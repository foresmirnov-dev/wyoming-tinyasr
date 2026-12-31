"""Tests for PCM decoding and anti-aliased resampling."""

from __future__ import annotations

from unittest import mock

import numpy as np
import pytest

from wyoming_tinyasr.audio import (
    _MAX_FIR_HALF_LEN,
    pcm_bytes_to_float32,
    pcm_to_float32_16k,
    resample_audio,
)


def test_pcm_16bit_mono_passthrough() -> None:
    t = np.linspace(0, 1.0, 16000, endpoint=False, dtype=np.float32)
    sine = 0.5 * np.sin(2.0 * np.pi * 440.0 * t)
    raw = (sine * 32767.0).astype("<i2").tobytes()
    out = pcm_to_float32_16k(raw, rate=16000, width=2, channels=1)
    assert out.dtype == np.float32
    assert len(out) == 16000
    assert np.allclose(out, sine, atol=1e-3)


def test_pcm_stereo_downmix() -> None:
    left = np.full(1600, 16384, dtype="<i2")
    right = np.full(1600, -16384, dtype="<i2")
    interleaved = np.column_stack((left, right)).reshape(-1).tobytes()
    out = pcm_bytes_to_float32(interleaved, width=2, channels=2)
    assert len(out) == 1600
    assert np.allclose(out, 0.0, atol=1e-5)


def test_pcm_widths_8_24_32() -> None:
    out8 = pcm_bytes_to_float32(bytes([128, 255, 0]), width=1, channels=1)
    assert np.isclose(out8[0], 0.0, atol=1e-4)
    assert out8[1] > 0.98 and out8[2] <= -0.99

    b24 = (
        bytes([0x00, 0x00, 0x00])
        + bytes([0x00, 0x00, 0x40])
        + bytes([0x00, 0x00, 0xC0])
    )
    out24 = pcm_bytes_to_float32(b24, width=3, channels=1)
    assert np.allclose(out24, [0.0, 0.5, -0.5], atol=1e-5)

    arr32 = np.array([0, 1 << 30, -(1 << 30)], dtype="<i4").tobytes()
    out32 = pcm_bytes_to_float32(arr32, width=4, channels=1)
    assert np.allclose(out32, [0.0, 0.5, -0.5], atol=1e-5)


def test_resample_48k_to_16k_preserves_speech_band_and_attenuates_aliasing() -> None:
    sr = 48000
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    sig = 0.5 * np.sin(2.0 * np.pi * 1000.0 * t) + 0.5 * np.sin(2.0 * np.pi * 18000.0 * t)
    out = resample_audio(sig, src_rate=48000, dst_rate=16000)
    assert len(out) == 16000
    freqs = np.fft.rfftfreq(len(out), 1.0 / 16000)
    mag = np.abs(np.fft.rfft(out)) / len(out)
    mag_1k = mag[np.argmin(np.abs(freqs - 1000.0))]
    mag_2k = mag[np.argmin(np.abs(freqs - 2000.0))]
    assert mag_1k > 0.2
    assert mag_2k < 0.01


def test_resample_44100_to_16k() -> None:
    t = np.linspace(0, 0.5, 22050, endpoint=False, dtype=np.float32)
    sig = 0.5 * np.sin(2.0 * np.pi * 500.0 * t)
    out = resample_audio(sig, src_rate=44100, dst_rate=16000)
    assert len(out) == 8000
    assert out.dtype == np.float32


def test_resample_8k_to_16k_nyquist_amplitude_not_doubled() -> None:
    """Even-length FFT upsampling must halve the real Nyquist bin (amplitude 0.5, not 1.0)."""
    n = 160
    nyq = (0.5 * ((-1.0) ** np.arange(n))).astype(np.float32)
    out = resample_audio(nyq, src_rate=8000, dst_rate=16000)
    assert len(out) == 320
    assert np.isclose(np.max(np.abs(out)), 0.5, atol=1e-3)


def test_resample_downsampling_preserves_real_nyquist_bin() -> None:
    """Even-length non-integer downsampling must keep full real Nyquist bin energy (~1.0)."""
    # 200 Hz cosine at 1000 Hz (n_in=100) -> dst_rate=400 Hz (n_out=40, Nyquist=200 Hz)
    t = np.linspace(0, 0.1, 100, endpoint=False, dtype=np.float64)
    sig = np.cos(2.0 * np.pi * 200.0 * t).astype(np.float32)
    out = resample_audio(sig, src_rate=1000, dst_rate=400)
    assert len(out) == 40
    # At exact Nyquist (200 Hz @ 400 Hz), alternating samples should be ~+1.0 / -1.0
    assert np.isclose(np.max(np.abs(out)), 1.0, atol=1e-2)


def test_resample_chunked_fft_for_long_non_integer_audio() -> None:
    """Audio > 10s at non-integer ratio must be processed in 10s chunks with exact output length."""
    sr = 11025
    dst = 16000
    duration_s = 12
    t = np.linspace(0, duration_s, sr * duration_s, endpoint=False, dtype=np.float32)
    sig = 0.4 * np.sin(2.0 * np.pi * 440.0 * t)
    with mock.patch("wyoming_tinyasr.audio.np.fft.rfft", wraps=np.fft.rfft) as spy_rfft:
        out = resample_audio(sig, src_rate=sr, dst_rate=dst)
    assert spy_rfft.call_count == 2
    assert len(out) == dst * 10 + dst * 2
    assert out.dtype == np.float32
    assert np.all(np.isfinite(out))


def test_resample_integer_decimation_caps_fir_half_len() -> None:
    """Large decimation factor must cap FIR half_len at _MAX_FIR_HALF_LEN (256 -> 513 taps)."""
    sig = np.zeros(4000, dtype=np.float32)
    with mock.patch("wyoming_tinyasr.audio.np.kaiser", wraps=np.kaiser) as spy_kaiser:
        out = resample_audio(sig, src_rate=192000, dst_rate=4000)
    assert spy_kaiser.call_count == 1
    tap_count = spy_kaiser.call_args.args[0]
    assert tap_count == 2 * _MAX_FIR_HALF_LEN + 1
    assert out.dtype == np.float32


def test_resample_tiny_arrays_and_clipping() -> None:
    for length in (1, 2):
        arr = np.full(length, 0.5, dtype=np.float32)
        out = resample_audio(arr, src_rate=48000, dst_rate=16000)
        assert len(out) == 1
        assert np.isclose(out[0], 0.5, atol=1e-5)

    square = np.concatenate([np.ones(400, dtype=np.float32), -np.ones(400, dtype=np.float32)])
    out_up = resample_audio(square, src_rate=8000, dst_rate=16000)
    out_dn = resample_audio(square, src_rate=48000, dst_rate=16000)
    assert np.max(out_up) <= 1.0 and np.min(out_up) >= -1.0
    assert np.max(out_dn) <= 1.0 and np.min(out_dn) >= -1.0


def test_invalid_pcm_args() -> None:
    with pytest.raises(ValueError):
        pcm_bytes_to_float32(b"\x00\x00", width=5, channels=1)
    with pytest.raises(ValueError):
        pcm_bytes_to_float32(b"\x00\x00", width=2, channels=0)
    with pytest.raises(ValueError):
        resample_audio(np.zeros(10, dtype=np.float32), src_rate=0, dst_rate=16000)
