"""Audio decoding helpers compatible with faster_whisper.audio."""

import os

import numpy as np


def decode_audio(input_file, sampling_rate: int = 16000) -> np.ndarray:
    """Decode an audio file to a mono float32 waveform.

    Mirrors the small part of faster_whisper.audio.decode_audio that
    consumers may use.  openai-whisper always decodes to 16 kHz mono
    float32 through ffmpeg.
    """
    import whisper.audio as whisper_audio

    if hasattr(input_file, "read"):
        data = input_file.read()
        audio = np.frombuffer(data, np.float32).copy()
    else:
        audio = whisper_audio.load_audio(os.fspath(input_file))

    if sampling_rate != 16000:
        try:
            import librosa

            audio = librosa.resample(
                audio, orig_sr=16000, target_sr=sampling_rate
            ).astype(np.float32)
        except Exception:  # pragma: no cover - optional dependency
            pass

    return np.ascontiguousarray(audio, dtype=np.float32)
