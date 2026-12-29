"""Regression tests for the public API. No model weights or network required."""

import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
import wave

from lrc_generator import LRCGenerator
from lrc_generator.models.omniasr import OmniASR


class LyricsTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_text_preserves_display_and_skips_blank_lines(self):
        path = self.root / "input.txt"
        path.write_bytes("  A!  \r\n \t\r\nカ\u3099ー\r\n".encode("utf-8-sig"))
        self.assertEqual(LRCGenerator.read_lyrics(path), ["  A!  ", "カ\u3099ー"])

    def test_json_formats(self):
        path = self.root / "input.json"
        lines = ["가", "B"]
        objects = [{"text": "가", "start": 5}, {"text": "B"}]
        for value in (lines, objects, {"lines": lines}, {"timestamps": objects},
                      {"lyrics": "가\n\nB"}):
            with self.subTest(value=value):
                path.write_text(json.dumps(value), encoding="utf-8")
                self.assertEqual(LRCGenerator.read_lyrics(path), lines)

    def test_invalid_lyrics_fail_before_audio_access(self):
        generator = LRCGenerator()
        for value in (" \r\n", [], ["A\nB"], [{"text": 1}],
                      {"lines": ["A"], "lyrics": "B"}, "a" * 50001):
            with self.subTest(kind=type(value), size=len(value)):
                with self.assertRaises(ValueError):
                    generator.generate("missing.wav", lyrics=value)

    def test_lyrics_source_is_exclusive(self):
        generator = LRCGenerator()
        with self.assertRaisesRegex(ValueError, "exactly one"):
            generator.generate("missing.wav")
        with self.assertRaisesRegex(ValueError, "exactly one"):
            generator.generate("missing.wav", "missing.txt", lyrics=["A"])


@unittest.skipUnless(
    all(importlib.util.find_spec(name) for name in ("torch", "torchaudio", "soundfile")),
    "Run in the project Docker image for audio and CTC tests",
)
class AlignmentTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.audio = Path(directory.name) / "input.wav"
        self.generator = LRCGenerator(device="cpu", local_files_only=True)
        self.network = Mock()
        self.model = OmniASR(self.network, {"<s>": 0, "a": 4, "b": 2}, "cpu")
        self.load = self.enterContext(patch.object(OmniASR, "load", return_value=self.model))

    def write_audio(self, frames, silent=False):
        with wave.open(str(self.audio), "wb") as output:
            output.setparams((1, 2, 16000, 0, "NONE", ""))
            output.writeframes((b"\0\0" if silent else b"\x10\0") * frames)

    def set_predictions(self, tokens):
        import torch

        # Simulate only the neural network. Keep real frame selection and CTC.
        logits = torch.full((1, len(tokens), 5), -10.0)
        logits[0, range(len(tokens)), tokens] = 10.0
        self.network.return_value.logits = logits

    def test_line_boundaries_and_repeated_token_across_lines(self):
        self.write_audio(3200)
        self.set_predictions([4, 4, 0, 4, 0, 2, 2, 2, 0])
        result = self.generator.generate(self.audio, lyrics=["A!", " ", "a B"])
        self.assertEqual(result, [
            {"text": "A!", "start": 0.0025, "end": 0.0425},
            {"text": "a B", "start": 0.0625, "end": 0.1625},
        ])

    def test_repeated_tokens_require_extra_frames(self):
        self.write_audio(1600)
        self.set_predictions([4, 0, 4, 0])
        with self.assertRaisesRegex(ValueError, "too short"):
            self.generator.generate(self.audio, lyrics=["aaa"])

    def test_silence_rejected_before_inference(self):
        self.write_audio(3200, silent=True)
        with self.assertRaisesRegex(ValueError, "silent"):
            self.generator.generate(self.audio, lyrics=["A"])
        self.network.assert_not_called()
        self.load.assert_not_called()

    def test_model_reused_across_calls(self):
        self.write_audio(1600)
        self.set_predictions([0, 4, 4, 0])
        for _ in range(2):
            self.generator.generate(self.audio, lyrics=["a"])
        self.load.assert_called_once_with(device="cpu", revision="main", local_files_only=True)
        self.assertEqual(self.network.call_count, 2)

    def test_overlapping_chunks_preserve_frame_grid(self):
        import torch

        def predict(batch):
            frames = (batch.shape[1] - 400) // 320 + 1
            return Mock(logits=torch.zeros(1, frames, 5))

        self.network.side_effect = predict
        waveform = torch.zeros(4 * 16000 + 800)
        emission, times = self.model.infer(waveform, [0, 2], chunk_seconds=1)
        expected = (torch.arange(202, dtype=torch.float64) * 320 + 199.5) / 16000
        self.assertEqual(self.network.call_count, 5)
        self.assertEqual(emission.shape, (1, 202, 2))
        torch.testing.assert_close(times, expected, rtol=0, atol=0)

    def test_invalid_probabilities_rejected(self):
        self.write_audio(1600)
        self.set_predictions([0, 4, 4, 0])
        self.network.return_value.logits[0, 1, 4] = float("nan")
        with self.assertRaisesRegex(RuntimeError, "non-finite probabilities"):
            self.generator.generate(self.audio, lyrics=["a"])
