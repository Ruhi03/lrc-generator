"""CLI regression tests without torch, model downloads or audio files."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from lrc_generator import main


class CliTests(unittest.TestCase):
    def setUp(self):
        self.generator = self.enterContext(patch("lrc_generator.cli.LRCGenerator"))
        self.enterContext(patch("lrc_generator.cli.logging.basicConfig"))
        self.rows = [{"text": "가 キー", "start": 0.25, "end": 1.5}]
        self.generator.return_value.generate.return_value = self.rows
        self.inputs = ["input.wav", "input.txt"]

    def test_stdout_and_options(self):
        with redirect_stdout(StringIO()) as output:
            main(self.inputs + ["--device", "cpu", "--offline", "--chunk-seconds", "3.5"])
        self.generator.assert_called_once_with(chunk_seconds=3.5, local_files_only=True, device="cpu")
        self.generator.return_value.generate.assert_called_once_with(*map(Path, self.inputs))
        self.assertEqual(output.getvalue(), json.dumps(self.rows, ensure_ascii=False, indent=2) + "\n")

    def test_output_file_matches_stdout(self):
        with TemporaryDirectory() as directory:
            dest = Path(directory) / "nested" / "result.json"
            with redirect_stdout(StringIO()) as expected:
                main(self.inputs)
            with redirect_stdout(StringIO()) as output:
                main(self.inputs + ["-o", str(dest)])
            self.assertEqual(output.getvalue(), "")
            self.assertEqual(dest.read_text(encoding="utf-8"), expected.getvalue())
            self.generator.assert_called_with(chunk_seconds=20.0, local_files_only=False, device="auto")

    def test_rejects_overwriting_either_input_before_generation(self):
        with TemporaryDirectory() as directory:
            inputs = [str(Path(directory) / name) for name in self.inputs]
            for name in inputs:
                with self.subTest(name=name), redirect_stderr(StringIO()) as err:
                    with self.assertRaises(SystemExit) as raised:
                        main(inputs + ["--output", name])
                    self.assertEqual(raised.exception.code, 2)
                    self.assertIn("must not overwrite", err.getvalue())
        self.generator.assert_not_called()
