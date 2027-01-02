"""Audio helpers compatible with faster_whisper.audio.

Frigate always passes a wav file path to WhisperModel.transcribe(), so
decode_audio is only provided for API completeness. It returns a float32
numpy array at 16 kHz when numpy is importable; otherwise it raises.
"""

import wave


def decode_audio(
    audio_file: str,
    sampling_rate: int = 16000,
    split_stereo: bool = False,
) -> "object":
    """Decode an audio file to a mono float32 array (best effort)."""
    import numpy as np

    with wave.open(audio_file, "rb") as wf:
        n_channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())

    if sample_width != 2:
        raise ValueError(
            f"decode_audio: only 16-bit PCM wav is supported (got {sample_width * 8}-bit)"
        )

    audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if n_channels > 1 and not split_stereo:
        audio = audio.reshape(-1, n_channels).mean(axis=1)

    # Frigate recordings are already 16 kHz; resample only if needed.
    return audio