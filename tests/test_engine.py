"""Unit and native integration tests for TinyASREngine ctypes binding."""

from __future__ import annotations

import concurrent.futures
import os
import wave
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from wyoming_tinyasr.audio import pcm_to_float32_16k
from wyoming_tinyasr.engine import (
    EXPECTED_ABI_VERSION,
    TinyASREngine,
    TinyASRError,
    _clamp_threads,
    _last_error_text,
    _read_model_bytes,
    _sanitize_c_str,
    find_library,
    find_model_dir,
    join_words,
    resolve_model_paths,
)

_FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
_RU_WAV = _FIXTURES_DIR / "ru_sample.wav"
_EN_WAV = _FIXTURES_DIR / "en_sample.wav"


def _read_wav_16k(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
        return pcm_to_float32_16k(
            raw,
            rate=wf.getframerate(),
            width=wf.getsampwidth(),
            channels=wf.getnchannels(),
        )


def _read_wav_raw(path: Path) -> tuple[bytes, int, int, int]:
    with wave.open(str(path), "rb") as wf:
        return (
            wf.readframes(wf.getnframes()),
            wf.getframerate(),
            wf.getsampwidth(),
            wf.getnchannels(),
        )


def _read_vmrss_kb() -> int:
    for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1])
    return 0


def _make_fake_model_dir(tmp_path: Path, *, with_lid: bool = False) -> Path:
    mdir = tmp_path / "models"
    mdir.mkdir()
    (mdir / "demo.tzf").write_bytes(b"tzf")
    (mdir / "silero_vad.onnx").write_bytes(b"vad")
    if with_lid:
        (mdir / "tinylid.bin").write_bytes(b"lid")
    return mdir


def _make_fake_lib(
    tmp_path: Path,
    *,
    abi: int = EXPECTED_ABI_VERSION,
) -> tuple[Path, mock.MagicMock]:
    lib_file = tmp_path / "libtinyasr.so.0"
    lib_file.write_bytes(b"fake")
    fake_lib = mock.MagicMock()
    fake_lib.tinyasr_version.return_value = abi
    fake_lib.tinyasr_last_error.return_value = b""
    fake_lib.tinyasr_load_file.return_value = 0x1001
    fake_lib.tinyasr_chunk_ms.return_value = 320
    fake_lib.tinyasr_lang_count.return_value = 2
    fake_lib.tinyasr_lang.side_effect = lambda _ptr, idx: [b"en", b"ru"][idx]
    fake_lib.tinylid_load.return_value = 0x2002
    fake_lib.tinylid_set_vad.return_value = 0
    fake_lib.tinyasr_file_new.return_value = 0x3003
    fake_lib.tinyasr_file_next.return_value = None
    return lib_file, fake_lib


# ---------------------------------------------------------------------------
# Pure unit tests (no native library or model files required)
# ---------------------------------------------------------------------------


def test_join_words() -> None:
    words = [
        {"text": "Hello,"},
        {"text": "world."},
        {"text": "\n\n", "join": True},
        {"text": "Next"},
        {"text": "line."},
    ]
    assert join_words(words) == "Hello, world.\n\nNext line."


def test_sanitize_c_str_and_clamp_threads() -> None:
    assert _sanitize_c_str("  hello\x00world  ") == "helloworld"
    assert _sanitize_c_str("\x00   ") is None
    assert _sanitize_c_str("x" * 100, max_len=10) == "x" * 10
    assert _clamp_threads(1) == 1
    assert _clamp_threads(256) == 256
    for bad in (0, -1, 257):
        with pytest.raises(TinyASRError, match="Invalid thread count"):
            _clamp_threads(bad)


def test_explicit_missing_paths_raise_immediately(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    missing = tmp_path / "does-not-exist"
    with pytest.raises(TinyASRError, match="Explicit libtinyasr path not found"):
        find_library(missing)
    with pytest.raises(TinyASRError, match="Explicit model directory not found"):
        find_model_dir(missing)

    monkeypatch.setenv("TINYASR_LIB", str(missing))
    with pytest.raises(TinyASRError, match="TINYASR_LIB path not found"):
        find_library(None)

    monkeypatch.setenv("TINYASR_MODEL_DIR", str(missing))
    with pytest.raises(TinyASRError, match="TINYASR_MODEL_DIR directory not found"):
        find_model_dir(None)


def test_resolve_model_paths_blocks_traversal(tmp_path: Path) -> None:
    mdir = _make_fake_model_dir(tmp_path)
    outside = tmp_path / "secret.tzf"
    outside.write_bytes(b"secret")
    with pytest.raises(TinyASRError, match="escapes model directory"):
        resolve_model_paths(model="../secret.tzf", model_dir=mdir)


def test_read_model_bytes_guards(tmp_path: Path) -> None:
    empty = tmp_path / "empty.bin"
    empty.write_bytes(b"")
    with pytest.raises(TinyASRError, match="empty"):
        _read_model_bytes(empty)

    big = tmp_path / "big.bin"
    big.write_bytes(b"123456")
    with pytest.raises(TinyASRError, match="exceeds size limit"):
        _read_model_bytes(big, max_bytes=4)

    with pytest.raises(TinyASRError, match="not a regular file"):
        _read_model_bytes(tmp_path)


def test_abi_version_mismatch_rejected_before_load(tmp_path: Path) -> None:
    mdir = _make_fake_model_dir(tmp_path)
    lib_file, fake_lib = _make_fake_lib(tmp_path, abi=9)
    with mock.patch("wyoming_tinyasr.engine.ctypes.CDLL", return_value=fake_lib):
        with pytest.raises(TinyASRError, match="ABI version 9"):
            TinyASREngine(model_dir=mdir, lib_path=lib_file, threads=1)
    fake_lib.tinyasr_load_file.assert_not_called()


def test_init_error_closes_native_handle_and_last_error_used(tmp_path: Path) -> None:
    mdir = _make_fake_model_dir(tmp_path)
    lib_file, fake_lib = _make_fake_lib(tmp_path)
    fake_lib.tinyasr_lang_count.return_value = 0

    with mock.patch("wyoming_tinyasr.engine.ctypes.CDLL", return_value=fake_lib):
        with pytest.raises(TinyASRError, match="reports no supported languages"):
            TinyASREngine(model_dir=mdir, lib_path=lib_file, threads=1)
    fake_lib.tinyasr_free.assert_called_once_with(0x1001)

    fake_lib.tinyasr_last_error.return_value = b"boom from rust"
    assert _last_error_text(fake_lib) == "boom from rust"


def test_closed_check_before_empty_and_no_lid_confidence_zero(tmp_path: Path) -> None:
    mdir = _make_fake_model_dir(tmp_path, with_lid=False)
    lib_file, fake_lib = _make_fake_lib(tmp_path)
    with mock.patch("wyoming_tinyasr.engine.ctypes.CDLL", return_value=fake_lib):
        with TinyASREngine(model_dir=mdir, lib_path=lib_file, threads=2, beam_size=1) as eng:
            assert not eng.has_lid
            lang, prob = eng.detect_language(np.ones(1600, dtype=np.float32))
            assert lang == "en"
            assert prob == 0.0
            # Context hint strips NUL bytes
            eng.transcribe(
                np.ones(1600, dtype=np.float32),
                language="en",
                context_title="Living\x00Room",
            )
            call_args = fake_lib.tinyasr_file_set_context.call_args.args
            assert call_args[1] == b"LivingRoom"

        assert eng.is_closed
        with pytest.raises(TinyASRError, match="closed"):
            eng.detect_language(np.empty(0, dtype=np.float32))
        with pytest.raises(TinyASRError, match="closed"):
            eng.transcribe(np.empty(0, dtype=np.float32))


# ---------------------------------------------------------------------------
# Native tests (require libtinyasr.so.0 + model files via TINYASR_MODEL_DIR)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def engine() -> TinyASREngine:
    eng = TinyASREngine(threads=4, beam_size=4)
    yield eng
    eng.close()
    assert eng.is_closed


@pytest.mark.native
def test_engine_metadata(engine: TinyASREngine) -> None:
    assert engine.abi_version == EXPECTED_ABI_VERSION
    assert "ru" in engine.languages
    assert "en" in engine.languages
    assert engine.resolve_language("ru-RU") == "ru"
    assert engine.resolve_language("en_US") == "en"
    with pytest.raises(TinyASRError):
        engine.resolve_language("zz")


@pytest.mark.native
def test_language_none_vs_explicit_auto_with_default_language() -> None:
    with TinyASREngine(threads=2, beam_size=1, default_language="ru") as eng:
        assert eng.has_lid
        t = np.linspace(0, 1.0, 16000, endpoint=False, dtype=np.float32)
        tone = (0.1 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
        with mock.patch.object(
            eng._lib, "tinylid_detect", wraps=eng._lib.tinylid_detect
        ) as spy_lid:
            res_default = eng.transcribe(tone, language=None)
            assert spy_lid.call_count == 0
            assert res_default.language == "ru"
            eng.transcribe(tone, language="auto")
            assert spy_lid.call_count == 1


@pytest.mark.native
def test_silence_tone_tiny_and_long_audio(engine: TinyASREngine) -> None:
    silence = np.zeros(16000 * 3, dtype=np.float32)
    assert engine.transcribe(silence, language="auto").text == ""
    assert engine.transcribe(silence, language="ru").text == ""
    assert engine.transcribe(silence, language="en").text == ""

    t = np.linspace(0, 2.0, 32000, endpoint=False, dtype=np.float32)
    tone = (0.2 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    assert engine.transcribe(tone, language="auto").text == ""

    # 10 ms short utterance and 65 s long silence
    short = np.zeros(160, dtype=np.float32)
    assert engine.transcribe(short, language="en").text == ""
    long_sil = np.zeros(16000 * 65, dtype=np.float32)
    assert engine.transcribe(long_sil, language="en").text == ""


@pytest.mark.native
def test_bundled_speech_fixtures_and_context_bias(engine: TinyASREngine) -> None:
    assert _RU_WAV.is_file() and _EN_WAV.is_file()

    ru_samples = _read_wav_16k(_RU_WAV)
    ru_res = engine.transcribe(ru_samples, language="auto")
    assert ru_res.language == "ru"
    assert ru_res.language_probability is not None and ru_res.language_probability > 0.7
    assert "погод" in ru_res.text.lower()
    assert ru_res.rtf < 0.25

    ru_raw, rate, width, ch = _read_wav_raw(_RU_WAV)
    ru_pcm_res = engine.transcribe_pcm(ru_raw, rate=rate, width=width, channels=ch, language="ru")
    assert ru_pcm_res.text == ru_res.text

    en_samples = _read_wav_16k(_EN_WAV)
    en_res = engine.transcribe(
        en_samples,
        language="auto",
        context_title="Living Room Lights",
        context_description="smart home lighting",
    )
    assert en_res.language == "en"
    assert en_res.language_probability is not None and en_res.language_probability > 0.7
    assert "light" in en_res.text.lower()
    assert en_res.rtf < 0.25


@pytest.mark.native
def test_thread_pool_concurrent_transcriptions(engine: TinyASREngine) -> None:
    ru_samples = _read_wav_16k(_RU_WAV)
    en_samples = _read_wav_16k(_EN_WAV)
    jobs = [ru_samples, en_samples] * 8

    def _run(buf: np.ndarray) -> str:
        return engine.transcribe(buf, language="auto").language

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        langs = list(pool.map(_run, jobs))
    assert langs == ["ru", "en"] * 8


@pytest.mark.native
def test_opt_in_external_wav(engine: TinyASREngine) -> None:
    wav_str = os.environ.get("TINYASR_TEST_WAV")
    if not wav_str or not Path(wav_str).is_file():
        return
    res = engine.transcribe(_read_wav_16k(Path(wav_str)), language="auto")
    assert res.text.strip() != ""
    assert res.rtf < 0.25


@pytest.mark.native
def test_repeated_transcriptions_no_vmrss_leak(engine: TinyASREngine) -> None:
    audio = _read_wav_16k(_RU_WAV)
    for _ in range(5):
        engine.transcribe(audio, language="ru")

    rss_before_kb = _read_vmrss_kb()
    for _ in range(40):
        engine.transcribe(audio, language="ru")
    rss_after_kb = _read_vmrss_kb()

    assert rss_before_kb > 0
    assert (rss_after_kb - rss_before_kb) < 8192
