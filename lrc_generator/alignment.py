"""Compact CTC targets and turn aligned frame spans into lyric timestamps."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, TypedDict

from .errors import InvalidAudio
from .normalization import build_targets

if TYPE_CHECKING:
    from torch import Tensor


class LyricSync(TypedDict):
    text: str
    start: float
    end: float


@dataclass
class AlignmentTargets:
    columns: list[int]
    ids: list[int]
    ranges: list[tuple[int, int]]


def prepare_targets(lines: list[str], vocab: dict[str, int]) -> AlignmentTargets:
    """Reserve index zero for blank and remap tokens to the selected columns."""
    ids, ranges = build_targets(lines, vocab)
    columns = [0] + sorted(set(ids))
    remap = {old: new for new, old in enumerate(columns)}
    return AlignmentTargets(columns, [remap[i] for i in ids], ranges)


def align_lyrics(
    lines: list[str],
    prepared: AlignmentTargets,
    emission: Tensor,
    frame_times: Tensor,
    *,
    duration: float,
    frame_seconds: float,
) -> list[LyricSync]:
    import torch
    import torchaudio.functional as F

    ids = prepared.ids
    targets = torch.tensor([ids], dtype=torch.int32)
    minimum = len(ids) + sum(a == b for a, b in zip(ids, ids[1:]))
    if emission.shape[1] < minimum:
        raise InvalidAudio("Audio is too short for these lyrics (including repeated characters)")
    if not torch.isfinite(emission).all():
        raise RuntimeError("Model produced non-finite probabilities")
    path, scores = F.forced_align(emission, targets, blank=0)
    spans = F.merge_tokens(path[0], scores[0], blank=0)
    if [span.token for span in spans] != ids:
        raise RuntimeError("CTC alignment did not cover all lyric tokens in order")
    if not torch.isfinite(scores).all():
        raise RuntimeError("CTC alignment produced invalid scores")
    half_frame = frame_seconds / 2
    result: list[LyricSync] = []
    for text, (first, last) in zip(lines, prepared.ranges, strict=True):
        start = max(0.0, float(frame_times[spans[first].start]) - half_frame)
        end = min(duration, float(frame_times[spans[last - 1].end - 1]) + half_frame)
        result.append({"text": text, "start": round(start, 4), "end": round(end, 4)})
    return result
