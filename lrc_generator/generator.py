"""LRC Generator: vocal WAV + lyrics -> [{text, start, end}], seconds from WAV start.

Python 3.11 / CUDA or CPU. No model download at import.

Usage:
    generator = LRCGenerator()
    result = generator.generate("vocals.wav", "lyrics.txt")
    result = generator.generate("vocals.wav", lyrics=["First line", "Second line"])

TXT: one sung line per line, UTF-8. JSON: ["line", ...], [{"text": "line"}, ...],
or {"lines": [...]}, {"timestamps": [...]}, {"lyrics": "multiline text"}.
Blank lines are ignored. Original display text is preserved; NFC normalization and
lowercase fallback are used only for alignment. Kana long-vowel marks are expanded
from the preceding kana for alignment only; this is not a full Japanese reading
converter. Unsupported letters/numbers raise
an error instead of silently returning fabricated timing. Times are CTC estimates,
not guaranteed sung-note ends; sustained notes and mismatched lyrics need editing.

Future FastAPI: reuse one instance and call generate in a worker thread (not directly
in an async route). Calls on the instance are serialized to bound memory use.

Attribution: adapted model conversion/configuration from Everyric2 by onpe,
Copyright 2026 onpe, Apache-2.0. See third_party/LICENSE-Everyric2.txt and NOTICE.
Source: https://github.com/onpe5679/Everyric2/blob/master/everyric2/alignment/omniasr_engine.py
Changes: standalone lazy-loading CUDA/CPU class, SentencePiece reader, strict input
validation, bounded overlapping inference with explicit frame times, compact CTC
vocabulary, JSON CLI. No Everyric2 server, translation, separation or melody code.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from pathlib import Path
from typing import Any, BinaryIO

from .alignment import LyricSync, align_lyrics, prepare_targets
from .audio import read_audio
from .errors import ModelLoadError
from .lyrics import parse_lyrics, read_lyrics
from .models.omniasr import OmniASR


DEFAULT_CHUNK_SECONDS = 20.0
DEVICES = ("auto", "cpu", "cuda")


class LRCGenerator:
    """Reusable aligner. First generate downloads ~1.3 GiB of model weights.

    device="auto" uses CUDA when available, otherwise CPU. CTC alignment uses CPU.
    chunk_seconds bounds model inference memory, not the full audio length.
    max_audio_seconds bounds total workload. Model files persist in HF_HOME.
    Set local_files_only=True after downloading for offline execution.
    revision can be a Hugging Face commit hash to freeze model assets.
    """

    MODEL_ID = OmniASR.MODEL_ID
    SAMPLE_RATE = OmniASR.SAMPLE_RATE
    STRIDE = OmniASR.STRIDE
    RECEPTIVE_FIELD = OmniASR.RECEPTIVE_FIELD

    def __init__(self, *, chunk_seconds: float = DEFAULT_CHUNK_SECONDS,
                 max_audio_seconds: float = 1800.0, revision: str = "main",
                 local_files_only: bool = False, device: str = "auto"):
        if not math.isfinite(chunk_seconds) or not 1 <= chunk_seconds <= 30:
            raise ValueError("chunk_seconds must be between 1 and 30")
        if not math.isfinite(max_audio_seconds) or max_audio_seconds <= 0:
            raise ValueError("max_audio_seconds must be positive")
        if device not in DEVICES:
            raise ValueError("device must be auto, cpu, or cuda")
        self.chunk_seconds = chunk_seconds
        self.max_audio_seconds = max_audio_seconds
        self.revision = revision
        self.local_files_only = local_files_only
        self.device = device
        self._model: OmniASR | None = None
        self._lock = threading.RLock()

    read_lyrics = staticmethod(read_lyrics)

    def _get_model(self) -> OmniASR:
        """Load once while generate holds the instance lock."""
        if self._model is None:
            try:
                self._model = OmniASR.load(
                    device=self.device, revision=self.revision, local_files_only=self.local_files_only
                )
            except Exception as exc:
                raise ModelLoadError("Unable to initialize the alignment model") from exc
        return self._model

    def generate(self, audio_path: str | Path | BinaryIO, lyrics_path: str | Path | None = None,
                 *, lyrics: Any = None) -> list[LyricSync]:
        """Return one {text, start, end} object per nonblank input line.

        Pass a WAV path or an open, seekable binary stream at its start.
        Supply exactly one of lyrics_path or lyrics. No disk output is performed.
        Raises ValueError for invalid input; model initialization raises ModelLoadError.
        """
        if (lyrics_path is None) == (lyrics is None):
            raise ValueError("Supply exactly one of lyrics_path or lyrics")
        lines = self.read_lyrics(lyrics_path) if lyrics_path is not None else parse_lyrics(lyrics)
        with self._lock:
            waveform = read_audio(
                audio_path, sample_rate=self.SAMPLE_RATE, max_audio_seconds=self.max_audio_seconds
            )
            model = self._get_model()
            started = time.perf_counter()
            targets = prepare_targets(lines, model.vocab)
            emission, frame_times = model.infer(
                waveform, targets.columns, chunk_seconds=self.chunk_seconds
            )
            result = align_lyrics(
                lines, targets, emission, frame_times,
                duration=waveform.numel() / self.SAMPLE_RATE,
                frame_seconds=self.STRIDE / self.SAMPLE_RATE,
            )
            logging.info("Inference and alignment finished in %.2fs (excludes model loading)",
                         time.perf_counter() - started)
            return result
