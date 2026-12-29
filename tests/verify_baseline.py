"""Run python -m tests.verify_baseline with the local CUDA cache and sample files."""

import json
from pathlib import Path
import unittest

from lrc_generator import LRCGenerator


class BaselineTests(unittest.TestCase):
    def test_cuda_alignment(self):
        root = Path(__file__).resolve().parents[1]
        expected = json.loads((root / "baseline.cuda.json").read_text(encoding="utf-8"))
        generator = LRCGenerator(device="cuda", local_files_only=True)
        actual = generator.generate(root / "vocals.wav", root / "lyrics.txt")
        self.assertTrue(actual)
        self.assertEqual(len(actual), len(expected))
        for index, (row, reference) in enumerate(zip(actual, expected), 1):
            with self.subTest(line=index):
                # Keep local lyrics out of assertion output.
                self.assertTrue(row["text"] == reference["text"], "Lyric text changed")
                self.assertEqual(row["start"], reference["start"])
                self.assertEqual(row["end"], reference["end"])


if __name__ == "__main__":
    unittest.main()
