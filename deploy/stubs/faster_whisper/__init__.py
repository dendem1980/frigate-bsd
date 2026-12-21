"""faster-whisper compatible adapter backed by openai-whisper (PyTorch).

FreeBSD has no ctranslate2 build, so this package provides the small subset
of the faster-whisper API that Frigate uses (WhisperModel,
BatchedInferencePipeline, download_model, decode_audio, format_timestamp)
and executes the actual inference through the openai-whisper package from
the FreeBSD ports tree.

compute_type is accepted for API compatibility but ignored: PyTorch runs
float32 on CPU here.  vad_filter is accepted and ignored; Whisper's own
no_speech_prob is still reported per segment.
"""

import logging

logger = logging.getLogger(__name__)

# One-time notice so logs make it obvious which backend is active.
logger.debug(
    "faster_whisper compatibility layer active: using openai-whisper "
    "(PyTorch, CPU float32); ctranslate2 not available on FreeBSD"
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
