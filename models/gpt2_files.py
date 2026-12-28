"""The pretrained GPT-2 small files: fetched once from Hugging Face into a per-user cache outside the repository.

The repository on the Hub is openai-community/gpt2 (OpenAI's weights, MIT licence). The revision is pinned and every
download is checked against its SHA-256. Weights are only ever read as safetensors, which cannot carry code; the
pickled copies in the same repository are never touched.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import os
import urllib.request
from pathlib import Path
from typing import Any

log = logging.getLogger("kaggle_agent.neural")

REPO, REVISION = "openai-community/gpt2", "607a30d783dfa663caf39e06633721c8d4cfcd7e"
FILES = {
    "config.json": "0daed7749b4f02b8f76240d5444551d7b08712dab4d0adb8239c56ba823bb7b4",
    "tokenizer.json": "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6",
    "model.safetensors": "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707",
}
PACKAGES = ("tokenizers", "safetensors")


def missing_packages() -> list[str]:
    return [p for p in PACKAGES if importlib.util.find_spec(p) is None]


def cache_dir() -> Path:
    """KAGGLE_AGENT_MODEL_CACHE, or a folder in the user's home that all checkouts of the repository share."""
    return Path(os.environ.get("KAGGLE_AGENT_MODEL_CACHE") or Path.home() / ".cache" / "kaggle-agent")


def _download(name: str, dest: Path) -> None:
    url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}"
    part = dest.with_name(f"{name}.{os.getpid()}.part")
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(url, timeout=60) as src, open(part, "wb") as out:
            while chunk := src.read(1 << 20):
                digest.update(chunk)
                out.write(chunk)
        if digest.hexdigest() != FILES[name]:
            raise RuntimeError(f"checksum mismatch for {name}")
        os.replace(part, dest)
    finally:
        part.unlink(missing_ok=True)


def gpt2_dir() -> Path:
    """The folder with GPT-2's files, downloading (550 MB, once) whatever is missing."""
    folder = cache_dir() / "gpt2"
    for name in FILES:
        if (folder / name).exists():
            continue
        folder.mkdir(parents=True, exist_ok=True)
        log.info("downloading %s of %s to %s", name, REPO, folder)
        try:
            _download(name, folder / name)
        except (OSError, RuntimeError) as exc:
            raise RuntimeError(f"gpt2row needs the pretrained GPT-2 weights, and {name} could not be downloaded from "
                               f"huggingface.co/{REPO} ({exc}). Check the connection, or put {', '.join(FILES)} of "
                               f"that repository into {folder}") from None
    return folder


def load_config(folder: Path) -> dict[str, Any]:
    return json.loads((folder / "config.json").read_text(encoding="utf-8"))
