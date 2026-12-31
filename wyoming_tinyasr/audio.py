"""PCM audio decoding, downmixing, and anti-aliased resampling to 16 kHz float32."""

from __future__ import annotations

import numpy as np

TARGET_SAMPLE_RATE = 16000
_MAX_FIR_HALF_LEN = 256
_FFT_CHUNK_SECONDS = 10


def pcm_bytes_to_float32(pcm: bytes, width: int, channels: int) -> np.ndarray:
    """Convert interleaved little-endian PCM bytes to mono float32 in [-1.0, 1.0]."""
    if not pcm:
        return np.empty(0, dtype=np.float32)

    if channels < 1:
        raise ValueError(f"Invalid channel count: {channels}")

    if width == 2:
        usable = len(pcm) - (len(pcm) % (2 * channels))
        if usable == 0:
            return np.empty(0, dtype=np.float32)
        samples = np.frombuffer(pcm[:usable], dtype="<i2").astype(np.float32) / 32768.0
    elif width == 1:
        usable = len(pcm) - (len(pcm) % channels)
        if usable == 0:
            return np.empty(0, dtype=np.float32)
        raw_u8 = np.frombuffer(pcm[:usable], dtype=np.uint8).astype(np.float32)
        samples = (raw_u8 - 128.0) / 128.0
    elif width == 3:
        frame_bytes = 3 * channels
        usable = len(pcm) - (len(pcm) % frame_bytes)
        if usable == 0:
            return np.empty(0, dtype=np.float32)
        raw = np.frombuffer(pcm[:usable], dtype=np.uint8).reshape(-1, 3)
        i32 = (
            raw[:, 0].astype(np.int32)
            | (raw[:, 1].astype(np.int32) << 8)
            | (raw[:, 2].astype(np.int32) << 16)
        )
        i32 = np.where(i32 & 0x800000, i32 - 0x1000000, i32)
        samples = i32.astype(np.float32) / 8388608.0
    elif width == 4:
        usable = len(pcm) - (len(pcm) % (4 * channels))
        if usable == 0:
            return np.empty(0, dtype=np.float32)
        samples = np.frombuffer(pcm[:usable], dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported PCM sample width: {width} bytes")

    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1, dtype=np.float32)

    return np.ascontiguousarray(samples, dtype=np.float32)


def _fft_resample_chunk(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    n_in = len(samples)
    n_out = max(1, int(round(n_in * dst_rate / src_rate)))
    if n_in == 1:
        out = np.full(n_out, float(samples[0]), dtype=np.float32)
        return np.ascontiguousarray(np.clip(out, -1.0, 1.0), dtype=np.float32)

    spectrum = np.fft.rfft(samples.astype(np.float64))
    n_spec_out = n_out // 2 + 1
    out_spectrum = np.zeros(n_spec_out, dtype=np.complex128)
    n_copy = min(len(spectrum), n_spec_out)
    out_spectrum[:n_copy] = spectrum[:n_copy]

    if n_out > n_in and n_in % 2 == 0:
        # Even-length upsampling: split the real Nyquist bin across +/- f_nyq
        out_spectrum[n_in // 2] *= 0.5
    elif n_out % 2 == 0 and n_copy == n_spec_out and n_spec_out < len(spectrum):
        # Even-length downsampling: preserve full real Nyquist bin energy
        out_spectrum[-1] = out_spectrum[-1].real * 2.0

    resampled = np.fft.irfft(out_spectrum, n=n_out) * (n_out / n_in)
    return np.ascontiguousarray(np.clip(resampled, -1.0, 1.0), dtype=np.float32)


def resample_audio(
    samples: np.ndarray,
    src_rate: int,
    dst_rate: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    """Resample mono float32 audio from src_rate to dst_rate with anti-aliasing."""
    if src_rate <= 0 or dst_rate <= 0:
        raise ValueError(f"Sample rates must be positive (got {src_rate} -> {dst_rate})")

    if len(samples) == 0 or src_rate == dst_rate:
        return np.ascontiguousarray(np.clip(samples, -1.0, 1.0), dtype=np.float32)

    # Exact integer downsampling (e.g. 48 kHz -> 16 kHz, 32 kHz -> 16 kHz)
    if src_rate > dst_rate and src_rate % dst_rate == 0:
        factor = src_rate // dst_rate
        if len(samples) <= 2:
            out = samples[::factor]
            return np.ascontiguousarray(np.clip(out, -1.0, 1.0), dtype=np.float32)
        cutoff = 0.45 / factor
        half_len = min(16 * factor, _MAX_FIR_HALF_LEN, (len(samples) - 1) // 2)
        n = np.arange(-half_len, half_len + 1, dtype=np.float64)
        kernel = 2.0 * cutoff * np.sinc(2.0 * cutoff * n) * np.kaiser(len(n), 6.0)
        kernel /= kernel.sum()
        filtered = np.convolve(samples.astype(np.float64), kernel, mode="same")
        out = np.clip(filtered[::factor], -1.0, 1.0)
        return np.ascontiguousarray(out, dtype=np.float32)

    # Chunk long non-integer buffers to keep FFT memory bounded
    chunk_len = src_rate * _FFT_CHUNK_SECONDS
    if len(samples) <= chunk_len:
        return _fft_resample_chunk(samples, src_rate, dst_rate)

    pieces = [
        _fft_resample_chunk(samples[start : start + chunk_len], src_rate, dst_rate)
        for start in range(0, len(samples), chunk_len)
    ]
    return np.ascontiguousarray(np.concatenate(pieces), dtype=np.float32)


def pcm_to_float32_16k(pcm: bytes, rate: int, width: int, channels: int) -> np.ndarray:
    """Decode raw PCM bytes and normalize to 16 kHz mono float32 in [-1.0, 1.0]."""
    mono = pcm_bytes_to_float32(pcm, width=width, channels=channels)
    return resample_audio(mono, src_rate=rate, dst_rate=TARGET_SAMPLE_RATE)
