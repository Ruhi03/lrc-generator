"""Single-flight alignment for one API process."""

from pathlib import Path
from threading import Lock
from typing import BinaryIO

from lrc_generator import LRCGenerator, LyricSync

from .exceptions import ServerBusy


class AlignmentService:
    def __init__(self, generator: LRCGenerator):
        self._generator = generator
        self._busy = Lock()

    def generate(self, audio_path: Path | BinaryIO, lyrics: str) -> list[LyricSync]:
        """Call from a synchronous route so inference runs off the event loop."""
        # The engine serializes callers by waiting. HTTP callers should fail fast.
        if not self._busy.acquire(blocking=False):
            raise ServerBusy()
        try:
            return self._generator.generate(audio_path, lyrics=lyrics)
        finally:
            self._busy.release()
