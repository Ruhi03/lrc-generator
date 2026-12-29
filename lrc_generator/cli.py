"""Command-line arguments and JSON output for lyric alignment."""

import argparse
import json
import logging
import time
from pathlib import Path

from .generator import DEFAULT_CHUNK_SECONDS, DEVICES, LRCGenerator


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Align vocal WAV with TXT/JSON lyrics on CUDA or CPU")
    parser.add_argument("audio", type=Path)
    parser.add_argument("lyrics", type=Path)
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument("--chunk-seconds", type=float, default=DEFAULT_CHUNK_SECONDS)
    parser.add_argument("--device", choices=DEVICES, default="auto",
                        help="Model inference device (default: auto); CTC alignment runs on CPU")
    parser.add_argument("--offline", action="store_true", help="Use cached model files only")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if args.output and args.output.resolve() in {args.audio.resolve(), args.lyrics.resolve()}:
        parser.error("Output must not overwrite an input file")
    started = time.perf_counter()
    generator = LRCGenerator(chunk_seconds=args.chunk_seconds, local_files_only=args.offline,
                             device=args.device)
    result = generator.generate(args.audio, args.lyrics)
    payload = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")
    logging.info("Finished in %.2fs (includes model loading/download)", time.perf_counter() - started)
