#!/usr/bin/env python3
"""Download and decompress official TinyASR model files from Hugging Face."""

from __future__ import annotations

import argparse
import gzip
import os
import shutil
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

BASE_URL = "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models"
_CHUNK_BYTES = 1024 * 1024


def default_model_dir() -> Path:
    env_dir = os.environ.get("TINYASR_MODEL_DIR")
    if env_dir and env_dir.strip():
        return Path(env_dir).expanduser()
    xdg_data = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return xdg_data / "tinyasr"


def _download_and_gunzip(filename: str, dest_dir: Path, *, force: bool = False) -> Path:
    if not filename.endswith(".gz"):
        raise ValueError(f"Expected a .gz artifact filename, got {filename!r}")
    target = dest_dir / filename[:-3]
    if target.is_file() and target.stat().st_size > 0 and not force:
        print(f"Skipping existing file: {target}")
        return target

    url = f"{BASE_URL}/{filename}"
    print(f"Downloading {url} -> {target}")
    req = urllib.request.Request(url, headers={"User-Agent": "tinyasr-model-downloader/1.0"})

    dest_dir.mkdir(parents=True, exist_ok=True)
    tmp_gz_path: Path | None = None
    tmp_out_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=dest_dir, suffix=".part.gz", delete=False) as tmp_gz:
            tmp_gz_path = Path(tmp_gz.name)
            with urllib.request.urlopen(req, timeout=120) as resp:
                shutil.copyfileobj(resp, tmp_gz, length=_CHUNK_BYTES)

        with tempfile.NamedTemporaryFile(dir=dest_dir, suffix=".part", delete=False) as tmp_out:
            tmp_out_path = Path(tmp_out.name)
            with gzip.open(tmp_gz_path, "rb") as src:
                shutil.copyfileobj(src, tmp_out, length=_CHUNK_BYTES)

        if tmp_out_path.stat().st_size <= 0:
            raise RuntimeError(f"Decompressed file for {filename} is empty")
        os.replace(tmp_out_path, target)
        tmp_out_path = None
        print(f"Saved {target} ({target.stat().st_size / (1024 * 1024):.1f} MiB)")
        return target
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"HTTP {exc.code} while downloading {url}") from exc
    finally:
        for leftover in (tmp_gz_path, tmp_out_path):
            if leftover is not None and leftover.exists():
                leftover.unlink(missing_ok=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download TinyASR (.tzf), Silero VAD, and optional TinyLID/TinyPAR models."
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=default_model_dir(),
        help="Destination directory (default: $TINYASR_MODEL_DIR or ~/.local/share/tinyasr)",
    )
    parser.add_argument(
        "--model",
        default="en-ru-uk",
        help="Model stem name on Hugging Face without .tzf.gz (default: en-ru-uk)",
    )
    parser.add_argument(
        "--no-lid",
        action="store_true",
        help="Skip downloading tinylid.bin (automatic language detection)",
    )
    parser.add_argument(
        "--with-para",
        action="store_true",
        help="Also download tinypar.tpar (optional paragraph/line-break formatter)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and overwrite existing files",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    model_stem = args.model.strip()
    if model_stem.endswith(".tzf.gz"):
        model_stem = model_stem[:-7]
    elif model_stem.endswith(".tzf"):
        model_stem = model_stem[:-4]
    if not model_stem or "/" in model_stem or "\\" in model_stem or ".." in model_stem:
        print(f"Error: invalid model name {args.model!r}", file=sys.stderr)
        return 2

    artifacts = [f"{model_stem}.tzf.gz", "silero_vad.onnx.gz"]
    if not args.no_lid:
        artifacts.append("tinylid.bin.gz")
    if args.with_para:
        artifacts.append("tinypar.tpar.gz")

    for name in artifacts:
        _download_and_gunzip(name, args.model_dir.expanduser(), force=args.force)

    print(f"Done. Export TINYASR_MODEL_DIR={args.model_dir.expanduser()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
