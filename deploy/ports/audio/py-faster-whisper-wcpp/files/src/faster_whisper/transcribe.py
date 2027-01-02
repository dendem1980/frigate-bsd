"""WhisperModel backed by the whisper.cpp CLI (whisper-cli).

Frigate uses this through faster_whisper.WhisperModel("small", ...) and
.transcribe(wav_path, language=..., beam_size=5). We shell out to
whisper-cli with JSON output and map the result back onto the
faster-whisper dataclasses (Segment / TranscriptionInfo).

Fields Frigate does not use (per-segment logprobs, word timestamps,
language probability) are filled with neutral defaults.
"""

import json
import logging
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import Optional

from faster_whisper.utils import download_model, find_model_file

logger = logging.getLogger(__name__)


def _whisper_cli() -> str:
    path = shutil.which("whisper-cli") or "/usr/local/bin/whisper-cli"
    if not os.path.isfile(path):
        raise RuntimeError(
            "whisper-cli not found; install the audio/whisper.cpp package"
        )
    return path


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


class WhisperModel:
    """Drop-in subset of faster_whisper.WhisperModel for whisper-cli."""

    def __init__(
        self,
        model_size_or_path: str = "small",
        device: str = "auto",
        compute_type: str = "default",
        download_root: Optional[str] = None,
        local_files_only: bool = False,
        cpu_threads: int = 0,
        num_workers: int = 1,
        **kwargs,
    ):
        # device/compute_type accepted for API compatibility; whisper.cpp
        # runs on CPU (OpenMP) and quantization is a property of the model
        # file, not of the loader.
        if device not in ("auto", "cpu", None):
            logger.warning(
                "whisper.cpp backend ignores device=%r (CPU only)", device
            )

        self.download_root = download_root or os.path.expanduser(
            "~/.cache/whisper"
        )
        os.makedirs(self.download_root, exist_ok=True)

        self.model_path = self._resolve_model(model_size_or_path, local_files_only)
        self.cpu_threads = cpu_threads or 0
        logger.debug("whisper.cpp model ready: %s", self.model_path)

    def _resolve_model(self, model_size_or_path: str, local_files_only: bool) -> str:
        # Explicit path to a .bin file?
        if os.path.isfile(model_size_or_path) and model_size_or_path.endswith(".bin"):
            return model_size_or_path

        found = find_model_file(str(model_size_or_path), [self.download_root])
        if found:
            return found

        if local_files_only:
            raise FileNotFoundError(
                f"Whisper model {model_size_or_path!r} not cached in "
                f"{self.download_root}"
            )

        # Download the ggml model (cached under download_root, same place
        # Frigate points MODEL_CACHE_DIR/whisper).
        return download_model(
            size_or_id=str(model_size_or_path),
            cache_dir=self.download_root,
            local_files_only=False,
        )

    @property
    def model(self):
        # Real faster-whisper exposes the CTranslate2 model; not applicable.
        return None

    def transcribe(
        self,
        audio,
        language: Optional[str] = None,
        task: str = "transcribe",
        log_progress: bool = False,
        beam_size: int = 5,
        best_of: int = 5,
        patience: float = 1.0,
        length_penalty: float = 1.0,
        repetition_penalty: float = 1.0,
        no_repeat_ngram_size: int = 0,
        temperature=0.0,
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
        clip_timestamps="0",
        hallucination_silence_threshold: Optional[float] = None,
        hotwords: Optional[str] = None,
        **kwargs,
    ):
        """Transcribe audio; returns (segment iterator, TranscriptionInfo).

        Honored: language, beam_size, task=translate. Accepted but ignored
        (no whisper-cli equivalent): vad_filter, multilingual,
        condition_on_previous_text, temperature sampling options.
        """
        if task not in ("transcribe", "translate"):
            raise ValueError(f"task must be 'transcribe' or 'translate', got {task!r}")

        audio_path = self._prepare_audio(audio)
        json_path = self._run_cli(audio_path, language, task, beam_size)

        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        segments = []
        duration = 0.0
        for i, item in enumerate(data.get("transcription", [])):
            offsets = item.get("offsets", {})
            start = offsets.get("from", 0) / 1000.0
            end = offsets.get("to", start * 1000) / 1000.0
            duration = max(duration, end)
            segments.append(
                Segment(
                    id=i,
                    seek=0,
                    start=start,
                    end=end,
                    text=item.get("text", ""),
                )
            )

        detected = (data.get("result") or {}).get("language") or (language or "en")
        # whisper-cli does not report a probability; an explicitly requested
        # language is taken as certain, auto-detected as "good enough".
        probability = 1.0 if language else 0.9

        info = TranscriptionInfo(
            language=detected,
            language_probability=probability,
            duration=duration,
            duration_after_vad=duration,
        )
        return iter(segments), info

    def _prepare_audio(self, audio) -> str:
        """Frigate passes a wav path; accept numpy arrays too."""
        if isinstance(audio, str):
            if not os.path.isfile(audio):
                raise FileNotFoundError(audio)
            return audio

        # numpy.ndarray: write a temporary 16 kHz mono wav.
        try:
            import numpy as np
            import wave
        except ImportError as e:  # pragma: no cover
            raise RuntimeError(
                "whisper.cpp backend needs a wav file path or numpy to "
                "convert arrays"
            ) from e

        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim > 1:
            audio = audio.mean(axis=-1)
        pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
        fd, path = tempfile.mkstemp(suffix=".wav", prefix="fw_wcpp_")
        os.close(fd)
        with wave.open(path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(pcm.tobytes())
        return path

    def _run_cli(self, audio_path: str, language, task: str, beam_size: int) -> str:
        cmd = [_whisper_cli(), "-m", self.model_path, "-f", audio_path, "-oj"]
        if task == "translate":
            cmd.append("-tr")
        if language:
            cmd += ["-l", str(language)]
        else:
            cmd += ["-l", "auto"]
        cmd += ["-bs", str(int(beam_size)), "-np", "-sns"]
        if self.cpu_threads:
            cmd += ["-t", str(int(self.cpu_threads))]

        fd, out_base = tempfile.mkstemp(suffix=".out", prefix="fw_wcpp_")
        os.close(fd)
        os.remove(out_base)  # whisper-cli appends .json itself
        cmd += ["-of", out_base]

        logger.debug("Running: %s", " ".join(cmd))
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=600
        )
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-5:]
            raise RuntimeError(
                f"whisper-cli failed (rc={proc.returncode}): {' | '.join(tail)}"
            )

        json_path = out_base + ".json"
        if not os.path.isfile(json_path):
            raise RuntimeError("whisper-cli produced no JSON output")
        return json_path


class BatchedInferencePipeline:
    """Not supported by the whisper.cpp CLI backend.

    Frigate only uses it for live (real-time) transcription, which is
    disabled in this deployment (audio_transcription.live_enabled: false).
    """

    def __init__(self, model: WhisperModel, batch_size: int = 16, **kwargs):
        raise NotImplementedError(
            "BatchedInferencePipeline is not available with the whisper.cpp "
            "CLI backend (live transcription is not supported)"
        )

    def transcribe(self, audio, **kwargs):
        raise NotImplementedError("live transcription is not supported")