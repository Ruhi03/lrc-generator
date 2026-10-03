"""Run with vocals.wav and lyrics.txt placed alongside this script."""

import json
import logging
from pathlib import Path

from lrc_generator import LRCGenerator


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    directory = Path(__file__).resolve().parent

    generator = LRCGenerator()
    result = generator.generate("./vocals.wav", "./lyrics.txt")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
