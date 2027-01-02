"""faster-whisper compatible adapter backed by the whisper.cpp CLI.

FreeBSD has no ctranslate2 build, so this package provides the small subset
of the faster-whisper API that Frigate uses (WhisperModel,
BatchedInferencePipeline, download_model, decode_audio, format_timestamp)
and executes the actual inference through the ``whisper-cli`` binary from
the FreeBSD ports tree (audio/whisper.cpp, ggml backend).

This is the lightweight backend: no PyTorch/torchvision stack is needed.
Models are ggml ``.bin`` files (optionally quantized, e.g. q5_1) cached
under the download_root / cache_dir given by Frigate.

compute_type, vad_filter and most sampling options are accepted for API
compatibility; beam_size and language are honored.
"""

import logging

logger = logging.getLogger(__name__)

# One-time notice so logs make it obvious which backend is active.
logger.debug(
    "faster_whisper compatibility layer active: using whisper.cpp CLI "
    "(ggml, CPU); ctranslate2 not available on FreeBSD"
)

from faster_whisper.audio import decode_audio
from faster_whisper.transcribe import BatchedInferencePipeline, WhisperModel
from faster_whisper.utils import available_models, download_model, format_timestamp
from faster_whisper.version import __version__

__all__ = [
    "available_models",
    "decode_audio",
    "WhisperModel",
    "BatchedInferencePipeline",
    "download_model",
    "format_timestamp",
    "__version__",
]