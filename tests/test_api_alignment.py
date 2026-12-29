"""Multipart requests through real WAV processing and CTC with synthetic logits."""

import importlib.util
import io
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import wave

from lrc_generator.models.omniasr import OmniASR


def wav(samples, rate=16000, channels=1):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setparams((channels, 2, rate, 0, "NONE", ""))
        output.writeframes(b"\x00\x10" * channels * samples)
    return buffer.getvalue()


@unittest.skipUnless(
    all(importlib.util.find_spec(name) for name in ("fastapi", "torch", "torchaudio", "soundfile")),
    "Run in the project Docker image for HTTP alignment tests",
)
class HttpAlignmentTests(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient

        from api.main import app

        self.network = Mock()
        model = OmniASR(self.network, {"<s>": 0, "가": 1, "나": 2, "キ": 3, "イ": 4}, "cpu")
        self.load = self.enterContext(patch.object(OmniASR, "load", return_value=model))
        self.client = self.enterContext(TestClient(app))

    def post(self, audio, lyrics):
        return self.client.post(
            "/api/v1/alignments",
            files={"audio": ("input.wav", audio, "audio/wav")},
            data={"lyrics": lyrics},
        )

    def predict(self, *tokens):
        """Use one controlled sequence per inference chunk, checking its frame count."""
        import torch

        sequences = iter(tokens)

        def forward(batch):
            ids = next(sequences)
            self.assertEqual(len(ids), (batch.shape[1] - 400) // 320 + 1)
            logits = torch.full((1, len(ids), 5), -10.0)
            logits[0, range(len(ids)), ids] = 10.0
            return SimpleNamespace(logits=logits)

        self.network.side_effect = forward

    def test_long_upload_then_short_clip_restarts_clock(self):
        # Two 20 s cores with 2 s of context each, followed by a separate 100 ms WAV.
        self.predict([1] + [0] * 1098, [0] * 1098 + [2], [0, 2, 2, 0])
        full = self.post(wav(40 * 16000), "가\r\n \r\n나")
        self.assertEqual(full.status_code, 200)
        self.assertEqual(full.json(), [
            {"text": "가", "start": 0.0025, "end": 0.0225},
            {"text": "나", "start": 39.9625, "end": 39.9825},
        ])
        clip = self.post(wav(1600), "나")
        self.assertEqual(clip.status_code, 200)
        self.assertEqual(clip.json(), [{"text": "나", "start": 0.0225, "end": 0.0625}])
        self.assertEqual(self.network.call_count, 3)
        self.load.assert_called_once()

    def test_stereo_resampling_preserves_original_display_text(self):
        self.predict([3, 0, 4, 0])
        response = self.post(wav(4800, rate=48000, channels=2), "キー!")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), [{"text": "キー!", "start": 0.0025, "end": 0.0625}])

    def test_below_minimum_duration_rejected_before_model_load(self):
        response = self.post(wav(1599), "가")
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["error"]["code"], "INVALID_AUDIO")
        self.load.assert_not_called()

    def test_repeated_syllables_need_more_frames_then_valid_retry(self):
        self.predict([1, 0, 1, 0], [1, 0, 1, 0])
        clip = wav(1600)
        failed = self.post(clip, "가가가")
        self.assertEqual(failed.status_code, 422)
        self.assertEqual(failed.json()["error"]["code"], "INVALID_AUDIO")
        retry = self.post(clip, "가가")
        self.assertEqual(retry.status_code, 200)
        self.assertEqual(retry.json(), [{"text": "가가", "start": 0.0025, "end": 0.0625}])
        self.load.assert_called_once()

    def test_non_wav_content_rejected_despite_wav_filename(self):
        import soundfile as sf

        buffer = io.BytesIO()
        sf.write(buffer, [0.25] * 1600, 16000, format="FLAC")
        response = self.post(buffer.getvalue(), "가")
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["error"]["code"], "INVALID_AUDIO_FORMAT")
        self.load.assert_not_called()
