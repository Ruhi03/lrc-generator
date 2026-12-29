"""Load and resample vocal WAV files on demand."""

from pathlib import Path
from typing import BinaryIO


def read_audio(path: str | Path | BinaryIO, *, sample_rate: int, max_audio_seconds: float):
    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio.functional as F

    with sf.SoundFile(str(path) if isinstance(path, Path) else path) as source:
        if source.format not in {"WAV", "WAVEX", "RF64"}:
            raise ValueError("Input audio must be WAV")
        duration = source.frames / source.samplerate
        if not 0.1 <= duration <= max_audio_seconds:
            raise ValueError(f"Audio duration must be 0.1–{max_audio_seconds} seconds")
        rate = source.samplerate
        audio = source.read(dtype="float32", always_2d=True).mean(axis=1)
    if not np.isfinite(audio).all():
        raise ValueError("Audio contains non-finite samples")
    if float(np.max(np.abs(audio))) < 1e-7:
        raise ValueError("Audio is silent")
    waveform = torch.from_numpy(audio)
    if rate != sample_rate:
        waveform = F.resample(waveform, rate, sample_rate)
    return waveform
