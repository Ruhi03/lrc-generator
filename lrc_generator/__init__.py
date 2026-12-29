"""Public API for vocal and lyric alignment."""

from .alignment import LyricSync
from .generator import LRCGenerator
from .normalization import _alignment_text

__all__ = ["LRCGenerator", "LyricSync", "main"]


def main(argv: list[str] | None = None) -> None:
    """Keep the package entry point without loading CLI code on library imports."""
    from .cli import main as run_cli

    run_cli(argv)
