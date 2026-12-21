"""faster-whisper compatible WhisperModel backed by openai-whisper.

Only the surface used by Frigate is implemented, but it is a real
implementation: audio is transcribed by the openai-whisper PyTorch model
installed from the FreeBSD ports tree.
"""

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator, Optional, Union

import numpy as np

from faster_whisper.utils import (
    _default_cache_dir,
    _model_path,
    _resolve_model_name,
    _verify_file,
)

logger = logging.getLogger(__name__)

_vad_warning_emitted = False


@dataclass
class Word:
    start: float
    end: float
    word: str
    probability: float = 1.0


@dataclass
class Segment:
    id: int
    seek: int
    start: float
    end: float
    text: str
    tokens: list = field(default_factory=list)
    avg_logprob: float = 0.0
    compression_ratio: float = 0.0
    no_speech_prob: float = 0.0
    words: Optional[list[Word]] = None
    temperature: float = 0.0


@dataclass
class TranscriptionInfo:
    language: str
    language_probability: float
    duration: float
    duration_after_vad: float
    all_language_probs: Optional[list] = None
    transcription_options: dict = field(default_factory=dict)
    vad_options: dict = field(default_factory=dict)


def _prepare_audio(audio: Any) -> Union[str, np.ndarray, None]:
    """Normalize faster-whisper style audio input for openai-whisper."""
    if audio is None:
        return None

    if isinstance(audio, (str, bytes, os.PathLike)):
        return os.fspath(audio)

    try:
        import torch

        if torch.is_tensor(audio):
            audio = audio.detach().cpu().numpy()
    except Exception:  # pragma: no cover - torch is a hard dependency
        pass

    if hasattr(audio, "read"):
        data = audio.read()
        audio = np.frombuffer(data, np.int16)

    array = np.asarray(audio)
    if array.size == 0:
        return None

    if array.dtype == np.int16:
        array = array.astype(np.float32) / 32768.0
    elif array.dtype == np.int32:
        array = array.astype(np.float32) / 2147483648.0
    elif array.dtype == np.uint8:
        array = (array.astype(np.float32) - 128.0) / 128.0
    elif array.dtype != np.float32:
        array = array.astype(np.float32)

    if array.ndim > 1:
        # (samples, channels) -> mono
        array = array.mean(axis=1)

    return np.ascontiguousarray(array, dtype=np.float32)


class WhisperModel:
    """Subset of faster_whisper.WhisperModel implemented with openai-whisper."""

    def __init__(
        self,
        model_size_or_path: str,
        device: str = "auto",
        device_index: int = 0,
        compute_type: str = "default",
        cpu_threads: int = 0,
        num_workers: int = 1,
        download_root: Optional[str] = None,
        local_files_only: bool = False,
        files: Optional[dict] = None,
        **model_kwargs,
    ):
        # Frigate hardcodes "small" for recordings post-processing.  On
        # memory-constrained hosts the float32 PyTorch "small" model may not
        # fit, so allow an explicit override without patching Frigate.  Live
        # transcription requests "tiny" and is never affected.
        if model_size_or_path == "small":
            override = os.environ.get("FRIGATE_WHISPER_SMALL_MODEL")
            if override:
                logger.info(
                    "FRIGATE_WHISPER_SMALL_MODEL=%s overrides the recordings "
                    "Whisper model (requested: small)",
                    override,
                )
                model_size_or_path = override

        self.model_size_or_path = model_size_or_path
        self.requested_device = device
        self.device = "cpu"
        self.compute_type = compute_type
        self.cpu_threads = cpu_threads
        self.num_workers = num_workers
        self.download_root = download_root or _default_cache_dir()
        self.local_files_only = local_files_only

        if device not in (None, "auto", "cpu"):
            logger.warning(
                "Whisper device %r requested but only CPU is supported by the "
                "openai-whisper backend on FreeBSD; falling back to CPU",
                device,
            )

        if compute_type not in ("default", "int8", "int8_float32", "float32", None):
            logger.debug("Ignoring compute_type=%s (PyTorch runs float32)", compute_type)

        self._configure_threads()
        self._model = self._load_model(model_size_or_path, local_files_only)

    def _configure_threads(self) -> None:
        import torch

        if self.cpu_threads and self.cpu_threads > 0:
            threads = self.cpu_threads
        else:
            env_threads = os.environ.get("FRIGATE_WHISPER_THREADS")
            if env_threads:
                try:
                    threads = int(env_threads)
                except ValueError:
                    threads = 0
            else:
                threads = 0

            if threads <= 0:
                # Keep several Frigate processes from each grabbing all cores.
                threads = max(1, min(8, os.cpu_count() or 1))

        try:
            torch.set_num_threads(threads)
            logger.debug("openai-whisper torch threads set to %s", threads)
        except Exception as exc:  # pragma: no cover
            logger.debug("Unable to set torch threads: %s", exc)

    def _load_model(self, model_size_or_path: str, local_files_only: bool):
        import whisper

        name = _resolve_model_name(model_size_or_path)

        if os.path.isfile(name):
            logger.debug("Loading Whisper checkpoint %s", name)
            return whisper.load_model(name, device="cpu", in_memory=False)

        os.makedirs(self.download_root, exist_ok=True)
        target = _model_path(name, self.download_root)

        if os.path.isfile(target):
            logger.debug("Loading cached Whisper checkpoint %s", target)
            return whisper.load_model(target, device="cpu", in_memory=False)

        if local_files_only:
            raise FileNotFoundError(
                f"Whisper model {name!r} is not cached in {self.download_root} "
                "and local_files_only=True"
            )

        logger.info(
            "Whisper model %s is not cached; downloading into %s",
            name,
            self.download_root,
        )
        return whisper.load_model(name, device="cpu", download_root=self.download_root)

    @property
    def model(self):
        """Underlying openai-whisper model (for advanced use)."""
        return self._model

    def transcribe(
        self,
        audio: Union[str, np.ndarray, Any],
        language: Optional[str] = None,
        task: str = "transcribe",
        log_progress: bool = False,
        beam_size: int = 5,
        best_of: int = 5,
        patience: float = 1.0,
        length_penalty: float = 1.0,
        repetition_penalty: float = 1.0,
        no_repeat_ngram_size: int = 0,
        temperature: Union[float, tuple] = 0.0,
        compression_ratio_threshold: float = 2.4,
        log_prob_threshold: float = -1.0,
        no_speech_threshold: float = 0.6,
        condition_on_previous_text: bool = True,
        prompt_reset_on_temperature: float = 0.5,
        initial_prompt: Optional[str] = None,
        prefix: Optional[str] = None,
        suppress_blank: bool = True,
        suppress_tokens: Optional[list[int]] = None,
        without_timestamps: bool = False,
        max_initial_timestamp: float = 1.0,
        word_timestamps: bool = False,
        prepend_punctuations: str = "\"'“¿([{-",
        append_punctuations: str = "\"'.。,，!！?？:：”)]}、",
        vad_filter: bool = False,
        vad_parameters: Optional[dict] = None,
        multilingual: bool = False,
        chunk_length: int = 30,
        clip_timestamps: Union[str, list] = "0",
        hallucination_silence_threshold: Optional[float] = None,
        hotwords: Optional[str] = None,
        **kwargs,
    ):
        """Transcribe audio and return (segment iterator, info).

        Accepted for compatibility but not used by the openai-whisper
        backend: vad_filter, vad_parameters, multilingual, chunk_length,
        hotwords, log_progress.
        """
        global _vad_warning_emitted

        import whisper

        if vad_filter and not _vad_warning_emitted:
            _vad_warning_emitted = True
            logger.info(
                "vad_filter=True is ignored by the openai-whisper backend; "
                "Whisper still reports no_speech_prob per segment"
            )

        prepared = _prepare_audio(audio)

        empty_info = TranscriptionInfo(
            language=language or "en",
            language_probability=0.0,
            duration=0.0,
            duration_after_vad=0.0,
            transcription_options={"task": task, "language": language},
            vad_options=vad_parameters or {},
        )

        if prepared is None:
            return iter(()), empty_info

        # Different openai-whisper releases expose different decoding
        # options.  Pass only the ones this release understands instead of
        # failing on a parameter that faster-whisper accepted.
        import inspect
        from dataclasses import fields as dataclass_fields

        from whisper.decoding import DecodingOptions

        allowed = set(inspect.signature(whisper.transcribe).parameters)
        allowed.update(f.name for f in dataclass_fields(DecodingOptions))

        candidates = {
            "task": task,
            "beam_size": beam_size,
            "best_of": best_of,
            "patience": patience,
            "length_penalty": length_penalty,
            "repetition_penalty": repetition_penalty,
            "no_repeat_ngram_size": no_repeat_ngram_size,
            "temperature": temperature,
            "compression_ratio_threshold": compression_ratio_threshold,
            "logprob_threshold": log_prob_threshold,
            "no_speech_threshold": no_speech_threshold,
            "condition_on_previous_text": condition_on_previous_text,
            "prompt_reset_on_temperature": prompt_reset_on_temperature,
            "initial_prompt": initial_prompt,
            "suppress_blank": suppress_blank,
            "without_timestamps": without_timestamps,
            "max_initial_timestamp": max_initial_timestamp,
            "word_timestamps": word_timestamps,
            "prepend_punctuations": prepend_punctuations,
            "append_punctuations": append_punctuations,
            "clip_timestamps": clip_timestamps,
            "hallucination_silence_threshold": hallucination_silence_threshold,
            "prefix": prefix,
            "suppress_tokens": suppress_tokens,
            "language": language or None,
            "fp16": False,
        }

        options = {k: v for k, v in candidates.items() if k in allowed and v is not None}
        options["verbose"] = None
        options["fp16"] = False

        result = whisper.transcribe(self._model, prepared, **options)

        raw_segments = result.get("segments") or []
        segments: list[Segment] = []

        for raw in raw_segments:
            words = None
            if word_timestamps and raw.get("words"):
                words = [
                    Word(
                        start=float(w.get("start", 0.0)),
                        end=float(w.get("end", 0.0)),
                        word=w.get("word", ""),
                        probability=float(w.get("probability", 1.0)),
                    )
                    for w in raw["words"]
                ]

            segments.append(
                Segment(
                    id=int(raw.get("id", len(segments))),
                    seek=int(raw.get("seek", 0)),
                    start=float(raw.get("start", 0.0)),
                    end=float(raw.get("end", 0.0)),
                    text=raw.get("text", ""),
                    tokens=list(raw.get("tokens", [])),
                    avg_logprob=float(raw.get("avg_logprob", 0.0)),
                    compression_ratio=float(raw.get("compression_ratio", 0.0)),
                    no_speech_prob=float(raw.get("no_speech_prob", 0.0)),
                    words=words,
                    temperature=float(raw.get("temperature", 0.0)),
                )
            )

        if isinstance(prepared, np.ndarray):
            duration = float(len(prepared)) / 16000.0
        elif segments:
            duration = float(segments[-1].end)
        else:
            duration = 0.0

        info = TranscriptionInfo(
            language=result.get("language") or language or "en",
            # openai-whisper does not expose the detection probability.
            language_probability=1.0 if result.get("language") else 0.0,
            duration=duration,
            duration_after_vad=duration,
            transcription_options={"task": task, "language": language},
            vad_options=vad_parameters or {},
        )

        return iter(segments), info


class BatchedInferencePipeline:
    """Compatibility wrapper; openai-whisper runs one chunk batch at a time."""

    def __init__(self, model: WhisperModel, batch_size: int = 16, **kwargs):
        if not isinstance(model, WhisperModel):
            raise TypeError(
                "BatchedInferencePipeline expects a faster_whisper.WhisperModel"
            )
        self.model = model
        self.batch_size = batch_size

    def transcribe(self, audio, **kwargs):
        return self.model.transcribe(audio, **kwargs)
