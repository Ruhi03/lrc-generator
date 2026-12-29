"""Read and validate lyrics without altering nonblank lines."""

import json
from pathlib import Path
from typing import Any

from .errors import InvalidLyrics


def parse_lyrics(value: Any) -> list[str]:
    if isinstance(value, dict):
        keys = [k for k in ("lines", "lyrics", "timestamps") if k in value]
        if len(keys) != 1:
            raise InvalidLyrics("JSON object must contain exactly one of lines/lyrics/timestamps")
        value = value[keys[0]]
    if isinstance(value, str):
        value = value.splitlines()
    if not isinstance(value, list):
        raise InvalidLyrics("Lyrics must be multiline text or a list of strings/text objects")
    lines = []
    for item in value:
        if isinstance(item, dict):
            item = item.get("text")
        if not isinstance(item, str):
            raise InvalidLyrics("Each lyric line must be a string or an object with text")
        if "\n" in item or "\r" in item:
            raise InvalidLyrics("Each list entry must contain only one lyric line")
        if item.strip():
            lines.append(item)
    if not lines:
        raise InvalidLyrics("Lyrics are empty")
    if sum(map(len, lines)) > 50000:
        raise InvalidLyrics("Lyrics exceed the 50,000-character limit")
    return lines


def read_lyrics(path: str | Path) -> list[str]:
    path = Path(path)
    if path.stat().st_size > 2_000_000:
        raise InvalidLyrics("Lyrics file exceeds 2 MB")
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".json":
        return parse_lyrics(json.loads(text))
    if path.suffix.lower() != ".txt":
        raise InvalidLyrics("Supported lyric file formats: .txt and .json")
    return parse_lyrics(text)
