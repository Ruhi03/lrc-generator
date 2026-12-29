"""Run python -m examples.generate with vocals.wav and lyrics.txt in the project root."""

import json
import logging
from pathlib import Path

from lrc_generator import LRCGenerator


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    directory = Path(__file__).resolve().parents[1]

    generator = LRCGenerator()
    result = generator.generate(directory / "vocals.wav", directory / "lyrics.txt")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
