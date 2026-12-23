"""Utility helpers compatible with faster_whisper.utils."""

import hashlib
import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)


def _models() -> dict:
    import whisper

    return whisper._MODELS


def available_models() -> list[str]:
    """Return the model names understood by the underlying backend."""
    return list(_models().keys())


def _default_cache_dir() -> str:
    cache_home = os.environ.get("XDG_CACHE_HOME") or os.path.join(
        os.path.expanduser("~"), ".cache"
    )
    return os.path.join(cache_home, "whisper")


def _resolve_model_name(size_or_id: str) -> str:
    """Map a faster-whisper model id to an openai-whisper model name/path."""
    if not isinstance(size_or_id, str):
        size_or_id = str(size_or_id)

    name = size_or_id.strip()

    if os.path.isdir(name):
        raise RuntimeError(
            "This faster-whisper compatibility layer is backed by "
            "openai-whisper and cannot load CTranslate2 model directories "
            f"({name!r}). Use a model name such as 'tiny' or 'small', or a "
            "path to an openai-whisper .pt checkpoint."
        )

    models = _models()
    if name in models:
        return name

    # faster-whisper accepts a few aliases; openai-whisper uses the same
    # canonical names, so only the common "large" shortcut needs mapping.
    aliases = {
        "large-v3-turbo": "large-v3",
        "turbo": "large-v3",
    }
    if name in aliases and aliases[name] in models:
        return aliases[name]

    if os.path.isfile(name):
        return name

    raise ValueError(
        f"Model {name!r} is not available. Known models: "
        + ", ".join(sorted(models))
    )


def _model_path(name: str, root: str) -> str:
    return os.path.join(root, os.path.basename(_models()[name]))


def _verify_file(path: str, url: str) -> bool:
    expected = url.split("/")[-2]
    try:
        with open(path, "rb") as f:
            digest = hashlib.sha256()
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
            return digest.hexdigest() == expected
    except OSError:
        return False


def download_model(
    size_or_id: str,
    output_dir: Optional[str] = None,
    local_files_only: bool = False,
    cache_dir: Optional[str] = None,
    revision: Optional[str] = None,
    **kwargs,
):
    """Ensure an openai-whisper checkpoint is available locally.

    The return value is the path to the downloaded checkpoint (the real
    faster-whisper returns a directory; Frigate ignores the value).
    """
    import whisper

    name = _resolve_model_name(size_or_id)

    if os.path.isfile(name):
        return name

    root = cache_dir or output_dir or _default_cache_dir()
    os.makedirs(root, exist_ok=True)

    url = _models()[name]
    target = _model_path(name, root)

    if os.path.isfile(target) and _verify_file(target, url):
        logger.debug("Whisper model already cached: %s", target)
        return target

    if local_files_only:
        raise FileNotFoundError(
            f"Whisper model {name!r} is not cached in {root} and "
            "local_files_only=True"
        )

    logger.info("Downloading Whisper model %s into %s", name, root)
    return whisper._download(url, root, in_memory=False)


def format_timestamp(
    seconds: float,
    always_include_hours: bool = False,
    decimal_marker: str = ".",
) -> str:
    """Format seconds as HH:MM:SS.mmm (faster-whisper compatible)."""
    assert seconds >= 0, "non-negative timestamp expected"
    milliseconds = round(seconds * 1000.0)

    hours = milliseconds // 3_600_000
    milliseconds -= hours * 3_600_000

    minutes = milliseconds // 60_000
    milliseconds -= minutes * 60_000

    secs = milliseconds // 1_000
    milliseconds -= secs * 1_000

    hours_marker = f"{hours:02d}:" if always_include_hours or hours > 0 else ""
    return (
        f"{hours_marker}{minutes:02d}:{secs:02d}{decimal_marker}{milliseconds:03d}"
    )
