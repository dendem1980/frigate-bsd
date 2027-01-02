"""Utility helpers compatible with faster_whisper.utils (whisper.cpp CLI backend).

Models are ggml ``.bin`` files published with the upstream whisper.cpp
project (https://huggingface.co/ggerganov/whisper.cpp). They are cached
under Frigate's MODEL_CACHE_DIR/whisper, exactly like the .pt checkpoints
the openai-whisper backend uses.
"""

import logging
import os
import shutil
import urllib.request

logger = logging.getLogger(__name__)

HF_REPO_URL = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main"

# Model sizes offered by upstream whisper.cpp (ggml format).
_MODELS = {
    "tiny",
    "tiny.en",
    "tiny-q5_1",
    "base",
    "base.en",
    "base-q5_1",
    "small",
    "small.en",
    "small-q5_1",
    "medium",
    "medium.en",
    "medium-q5_1",
    "large-v1",
    "large-v2",
    "large-v3",
    "large-v3-turbo",
    "distil-large-v3",
    "distil-large-v3.5",
}


def available_models() -> list[str]:
    """Return the model names understood by the whisper.cpp backend."""
    return sorted(_MODELS)


def _default_cache_dir() -> str:
    cache_home = os.environ.get("XDG_CACHE_HOME") or os.path.join(
        os.path.expanduser("~"), ".cache"
    )
    return os.path.join(cache_home, "whisper")


def _normalize_name(size_or_id) -> str:
    name = str(size_or_id).strip()
    # Accept full paths / CTranslate2-style directories defensively.
    if os.sep in name:
        name = os.path.basename(name.rstrip(os.sep))
    if name.endswith(".bin"):
        name = name[: -len(".bin")]
    if name.startswith("ggml-"):
        name = name[len("ggml-"):]
    return name


def find_model_file(name: str, search_dirs: list[str]) -> str | None:
    """Locate a ggml model file for ``name`` (with quantized fallbacks)."""
    name = _normalize_name(name)
    candidates = [name]
    # Prefer full precision, then common quantizations.
    for quant in ("q5_1", "q5_0", "q4_0", "q4_1", "q8_0"):
        candidates.append(f"{name}-{quant}")
    for directory in search_dirs:
        if not directory:
            continue
        for candidate in candidates:
            path = os.path.join(directory, f"ggml-{candidate}.bin")
            if os.path.isfile(path):
                return path
    return None


def format_timestamp(
    seconds: float,
    always_include_hours: bool = False,
    decimal_marker: str = ".",
) -> str:
    """Format seconds as a timestamp (SRT/VTT style), like faster-whisper."""
    assert seconds >= 0, "non-negative timestamp expected"
    milliseconds = round(seconds * 1000.0)

    hours = milliseconds // 3_600_000
    milliseconds -= hours * 3_600_000
    minutes = milliseconds // 60_000
    milliseconds -= minutes * 60_000
    seconds_part = milliseconds // 1_000
    milliseconds -= seconds_part * 1_000

    hours_marker = f"{hours:02d}:" if always_include_hours or hours > 0 else ""
    return (
        f"{hours_marker}{minutes:02d}:{seconds_part:02d}"
        f"{decimal_marker}{milliseconds:03d}"
    )


def download_model(
    size_or_id: str,
    output_dir: str | None = None,
    local_files_only: bool = False,
    cache_dir: str | None = None,
    revision: str | None = None,
    **kwargs,
):
    """Ensure a whisper.cpp ggml model is available locally.

    Returns the path to the downloaded .bin file (the real faster-whisper
    returns a directory; Frigate ignores the value).
    """
    name = _normalize_name(size_or_id)
    directory = cache_dir or output_dir or _default_cache_dir()
    os.makedirs(directory, exist_ok=True)

    existing = find_model_file(name, [directory])
    if existing:
        logger.debug("Whisper model already cached: %s", existing)
        return existing

    if local_files_only:
        raise FileNotFoundError(
            f"Whisper model {size_or_id!r} not found in {directory} and "
            "local_files_only=True"
        )

    url = f"{HF_REPO_URL}/ggml-{name}.bin"
    target = os.path.join(directory, f"ggml-{name}.bin")
    tmp = f"{target}.download"
    logger.info("Downloading whisper.cpp model %s -> %s", url, target)
    try:
        with urllib.request.urlopen(url) as response, open(tmp, "wb") as out:
            shutil.copyfileobj(response, out)
        os.replace(tmp, target)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return target