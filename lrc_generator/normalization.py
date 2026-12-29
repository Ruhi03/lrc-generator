"""Normalize alignment text while preserving displayed lyrics."""

import unicodedata

from .errors import InvalidLyrics, UnsupportedCharacter

_VOWEL_GROUPS = {
    "あ": "ぁあかがさざただなはばぱまゃやらゎわ",
    "い": "ぃいきぎしじちぢにひびぴみりゐ",
    "う": "ぅうくぐすずつづぬふぶぷむゅゆるゔ",
    "え": "ぇえけげせぜてでねへべぺめれゑ",
    "お": "ぉおこごそぞとどのほぼぽもょよろを",
    "ア": "ァアカガサザタダナハバパマャヤラヮワヵヷ",
    "イ": "ィイキギシジチヂニヒビピミリヰヸ",
    "ウ": "ゥウクグスズツヅヌフブプムュユルヴ",
    "エ": "ェエケゲセゼテデネヘベペメレヱヶヹ",
    "オ": "ォオコゴソゾトドノホボポモョヨロヲヺ",
}
_VOWELS = {kana: vowel for vowel, group in _VOWEL_GROUPS.items() for kana in group}


def _alignment_text(text: str) -> str:
    """Expand Japanese long-vowel marks without changing the displayed lyrics."""
    normalized = []
    for char in unicodedata.normalize("NFC", text):
        if char == "ー" and normalized:
            char = _VOWELS.get(normalized[-1], char)
        normalized.append(char)
    return "".join(normalized)


def build_targets(
    lines: list[str], vocab: dict[str, int]
) -> tuple[list[int], list[tuple[int, int]]]:
    ids, ranges = [], []
    for index, line in enumerate(lines, 1):
        first = len(ids)
        unsupported = set()
        for char in _alignment_text(line):
            if unicodedata.category(char)[0] not in "LMN":
                continue
            token = vocab.get(char, vocab.get(char.lower()))
            if token is None or token == 0:
                unsupported.add(char)
            else:
                ids.append(token)
        if unsupported:
            raise UnsupportedCharacter(
                f"Line {index}: unsupported characters {sorted(unsupported)!r}; "
                "use a phonetic spelling for alignment"
            )
        if first == len(ids):
            raise InvalidLyrics(f"Line {index} has no alignable characters")
        ranges.append((first, len(ids)))
    return ids, ranges
