"""LRC Generator: vocal WAV + lyrics -> [{text, start, end}], seconds from WAV start.

Python 3.11 / CUDA or CPU. No model download at import.

Usage:
    generator = LRCGenerator()
    result = generator.generate("vocals.wav", "lyrics.txt")
    result = generator.generate("vocals.wav", lyrics=["First line", "Second line"])
    python lrc_generator.py vocals.wav lyrics.json --output result.json

TXT: one sung line per line, UTF-8. JSON: ["line", ...], [{"text": "line"}, ...],
or {"lines": [...]}, {"timestamps": [...]}, {"lyrics": "multiline text"}.
Blank lines are ignored. Original display text is preserved; NFC normalization and
lowercase fallback are used only for alignment. Kana long-vowel marks are expanded
from the preceding kana for alignment only; this is not a full Japanese reading
converter. Unsupported letters/numbers raise
an error instead of silently returning fabricated timing. Times are CTC estimates,
not guaranteed sung-note ends; sustained notes and mismatched lyrics need editing.

Future FastAPI: reuse one instance and call generate in a worker thread (not directly
in an async route). Calls on the instance are serialized to bound memory use.

Attribution: adapted model conversion/configuration from Everyric2 by onpe,
Copyright 2026 onpe, Apache-2.0. See third_party/LICENSE-Everyric2.txt and NOTICE.
Source: https://github.com/onpe5679/Everyric2/blob/master/everyric2/alignment/omniasr_engine.py
Changes: standalone lazy-loading CUDA/CPU class, SentencePiece reader, strict input
validation, bounded overlapping inference with explicit frame times, compact CTC
vocabulary, JSON CLI. No Everyric2 server, translation, separation or melody code.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import threading
import time
import unicodedata
from pathlib import Path
from typing import Any, TypedDict


class LyricSync(TypedDict):
    text: str
    start: float
    end: float


def _alignment_text(text: str) -> str:
    """Expand Japanese long-vowel marks without changing the displayed lyrics."""
    vowel_groups = {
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
    vowels = {kana: vowel for vowel, group in vowel_groups.items() for kana in group}
    normalized = []
    for char in unicodedata.normalize("NFC", text):
        if char == "ー" and normalized:
            char = vowels.get(normalized[-1], char)
        normalized.append(char)
    return "".join(normalized)


class LRCGenerator:
    """Reusable aligner. First generate downloads ~1.3 GiB of model weights.

    device="auto" uses CUDA when available, otherwise CPU. CTC alignment uses CPU.
    chunk_seconds bounds model inference memory, not the full audio length.
    max_audio_seconds bounds total workload. Model files persist in HF_HOME.
    Set local_files_only=True after downloading for offline execution.
    revision can be a Hugging Face commit hash to freeze model assets.
    """

    MODEL_ID = "facebook/omniASR-CTC-300M"
    SAMPLE_RATE = 16000
    STRIDE = 320
    RECEPTIVE_FIELD = 400

    def __init__(self, *, chunk_seconds: float = 20.0,
                 max_audio_seconds: float = 1800.0, revision: str = "main",
                 local_files_only: bool = False, device: str = "auto"):
        if not math.isfinite(chunk_seconds) or not 1 <= chunk_seconds <= 30:
            raise ValueError("chunk_seconds must be between 1 and 30")
        if not math.isfinite(max_audio_seconds) or max_audio_seconds <= 0:
            raise ValueError("max_audio_seconds must be positive")
        if device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device must be auto, cpu, or cuda")
        self.chunk_seconds = chunk_seconds
        self.max_audio_seconds = max_audio_seconds
        self.revision = revision
        self.local_files_only = local_files_only
        self.device = device
        self._device = None
        self._model = None
        self._vocab: dict[str, int] = {}
        self._lock = threading.RLock()

    @staticmethod
    def _parse_lyrics(value: Any) -> list[str]:
        if isinstance(value, dict):
            keys = [k for k in ("lines", "lyrics", "timestamps") if k in value]
            if len(keys) != 1:
                raise ValueError("JSON object must contain exactly one of lines/lyrics/timestamps")
            value = value[keys[0]]
        if isinstance(value, str):
            value = value.splitlines()
        if not isinstance(value, list):
            raise ValueError("Lyrics must be multiline text or a list of strings/text objects")
        lines = []
        for item in value:
            if isinstance(item, dict):
                item = item.get("text")
            if not isinstance(item, str):
                raise ValueError("Each lyric line must be a string or an object with text")
            if "\n" in item or "\r" in item:
                raise ValueError("Each list entry must contain only one lyric line")
            if item.strip():
                lines.append(item)
        if not lines:
            raise ValueError("Lyrics are empty")
        if sum(map(len, lines)) > 50000:
            raise ValueError("Lyrics exceed the 50,000-character limit")
        return lines

    @classmethod
    def read_lyrics(cls, path: str | Path) -> list[str]:
        path = Path(path)
        if path.stat().st_size > 2_000_000:
            raise ValueError("Lyrics file exceeds 2 MB")
        text = path.read_text(encoding="utf-8-sig")
        if path.suffix.lower() == ".json":
            return cls._parse_lyrics(json.loads(text))
        if path.suffix.lower() != ".txt":
            raise ValueError("Supported lyric file formats: .txt and .json")
        return cls._parse_lyrics(text)

    def _load_model(self) -> None:
        if self._model is not None:
            return
        import torch
        import sentencepiece as spm
        from huggingface_hub import hf_hub_download
        from transformers import Wav2Vec2Config, Wav2Vec2ForCTC

        device = self.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; check GPU access or use device='cpu'")
        started = time.perf_counter()

        def download(filename: str) -> str:
            return hf_hub_download(self.MODEL_ID, filename, revision=self.revision,
                                   local_files_only=self.local_files_only)

        logging.info("Loading %s (first use may download model files)", self.MODEL_ID)
        tokenizer = spm.SentencePieceProcessor(model_file=download("omniASR_tokenizer.model"))
        vocab = {tokenizer.id_to_piece(i): i for i in range(tokenizer.get_piece_size())}
        if vocab.get("<s>") != 0:
            raise RuntimeError("Unexpected tokenizer: expected CTC blank <s> at index 0")
        config = Wav2Vec2Config(
            vocab_size=len(vocab), hidden_size=1024, num_hidden_layers=24,
            num_attention_heads=16, intermediate_size=4096, hidden_act="gelu",
            feat_extract_norm="layer", feat_extract_activation="gelu",
            conv_dim=(512,) * 7, conv_stride=(5, 2, 2, 2, 2, 2, 2),
            conv_kernel=(10, 3, 3, 3, 3, 2, 2), conv_bias=True,
            num_conv_pos_embeddings=128, num_conv_pos_embedding_groups=16,
            do_stable_layer_norm=True, apply_spec_augment=False,
            layer_norm_eps=1e-5, pad_token_id=0,
        )
        raw = torch.load(download("omniASR-CTC-300M.pt"), map_location="cpu", weights_only=True)
        model = Wav2Vec2ForCTC(config)
        missing, unexpected = model.load_state_dict(_convert_state_dict(raw["model"]), strict=False)
        if unexpected or set(missing) - {"wav2vec2.masked_spec_embed"}:
            raise RuntimeError(f"Checkpoint mismatch: missing={missing}, unexpected={unexpected}")
        model.to(device).eval()
        self._device = device
        self._vocab, self._model = vocab, model
        logging.info("Model ready on %s in %.2fs (includes download if needed)",
                     device, time.perf_counter() - started)

    def _targets(self, lines: list[str]) -> tuple[list[int], list[tuple[int, int]]]:
        ids, ranges = [], []
        for index, line in enumerate(lines, 1):
            first = len(ids)
            unsupported = set()
            for char in _alignment_text(line):
                if unicodedata.category(char)[0] not in "LMN":
                    continue
                token = self._vocab.get(char, self._vocab.get(char.lower()))
                if token is None or token == 0:
                    unsupported.add(char)
                else:
                    ids.append(token)
            if unsupported:
                raise ValueError(f"Line {index}: unsupported characters {sorted(unsupported)!r}; "
                                 "use a phonetic spelling for alignment")
            if first == len(ids):
                raise ValueError(f"Line {index} has no alignable characters")
            ranges.append((first, len(ids)))
        return ids, ranges

    def _read_audio(self, path: str | Path):
        import numpy as np
        import soundfile as sf
        import torch
        import torchaudio.functional as F

        with sf.SoundFile(str(path)) as source:
            if source.format not in {"WAV", "WAVEX", "RF64"}:
                raise ValueError("Input audio must be WAV")
            duration = source.frames / source.samplerate
            if not 0.1 <= duration <= self.max_audio_seconds:
                raise ValueError(f"Audio duration must be 0.1–{self.max_audio_seconds} seconds")
            rate = source.samplerate
            audio = source.read(dtype="float32", always_2d=True).mean(axis=1)
        if not np.isfinite(audio).all():
            raise ValueError("Audio contains non-finite samples")
        if float(np.max(np.abs(audio))) < 1e-7:
            raise ValueError("Audio is silent")
        waveform = torch.from_numpy(audio)
        if rate != self.SAMPLE_RATE:
            waveform = F.resample(waveform, rate, self.SAMPLE_RATE)
        return waveform

    def _emissions(self, waveform, columns: list[int]):
        import torch

        # Keep only target columns + blank, preserving original log probabilities.
        # Model forward is bounded; CTC DP does not allocate a full multilingual vocab.
        core = round(self.chunk_seconds * self.SAMPLE_RATE / self.STRIDE) * self.STRIDE
        context = 2 * self.SAMPLE_RATE  # 2 seconds on both sides, aligned to stride.
        n = waveform.numel()
        pieces, times = [], []
        with torch.inference_mode():
            for left in range(0, n, core):
                right = min(left + core, n)
                start, end = max(0, left - context), min(n, right + context)
                chunk = waveform[start:end].to(self._device)
                if chunk.numel() < self.RECEPTIVE_FIELD:
                    continue
                chunk = (chunk - chunk.mean()) / torch.sqrt(chunk.var(unbiased=False) + 1e-7)
                logits = self._model(chunk.unsqueeze(0)).logits.float()
                centers = (torch.arange(logits.shape[1], dtype=torch.float64) * self.STRIDE
                           + start + (self.RECEPTIVE_FIELD - 1) / 2)
                keep = (centers >= left) & (centers < right)
                # Transfer only relevant probabilities; keep long-song accumulation on CPU.
                selected = logits.log_softmax(-1)[:, :, columns].cpu()
                pieces.append(selected[:, keep, :].contiguous())
                del logits, selected, chunk
                times.append(centers[keep] / self.SAMPLE_RATE)
                logging.info("Audio analyzed: %.1f / %.1f seconds", right / self.SAMPLE_RATE,
                             n / self.SAMPLE_RATE)
        if not pieces:
            raise ValueError("Audio is too short to analyze")
        return torch.cat(pieces, dim=1), torch.cat(times)

    def generate(self, audio_path: str | Path, lyrics_path: str | Path | None = None,
                 *, lyrics: Any = None) -> list[LyricSync]:
        """Return one {text, start, end} object per nonblank input line.

        Supply exactly one of lyrics_path or lyrics. No disk output is performed.
        Raises ValueError for invalid input; model/download failures propagate.
        """
        if (lyrics_path is None) == (lyrics is None):
            raise ValueError("Supply exactly one of lyrics_path or lyrics")
        lines = self.read_lyrics(lyrics_path) if lyrics_path is not None else self._parse_lyrics(lyrics)
        with self._lock:
            import torch
            import torchaudio.functional as F

            waveform = self._read_audio(audio_path)
            self._load_model()
            started = time.perf_counter()
            ids, ranges = self._targets(lines)
            columns = [0] + sorted(set(ids))
            remap = {old: new for new, old in enumerate(columns)}
            targets = torch.tensor([[remap[i] for i in ids]], dtype=torch.int32)
            emission, frame_times = self._emissions(waveform, columns)
            minimum = len(ids) + sum(a == b for a, b in zip(ids, ids[1:]))
            if emission.shape[1] < minimum:
                raise ValueError("Audio is too short for these lyrics (including repeated characters)")
            if not torch.isfinite(emission).all():
                raise RuntimeError("Model produced non-finite probabilities")
            path, scores = F.forced_align(emission, targets, blank=0)
            spans = F.merge_tokens(path[0], scores[0], blank=0)
            if [span.token for span in spans] != targets[0].tolist():
                raise RuntimeError("CTC alignment did not cover all lyric tokens in order")
            if not torch.isfinite(scores).all():
                raise RuntimeError("CTC alignment produced invalid scores")
            duration = waveform.numel() / self.SAMPLE_RATE
            half_frame = self.STRIDE / self.SAMPLE_RATE / 2
            result: list[LyricSync] = []
            for text, (first, last) in zip(lines, ranges):
                start = max(0.0, float(frame_times[spans[first].start]) - half_frame)
                end = min(duration, float(frame_times[spans[last - 1].end - 1]) + half_frame)
                result.append({"text": text, "start": round(start, 4), "end": round(end, 4)})
            logging.info("Inference and alignment finished in %.2fs (excludes model loading)",
                         time.perf_counter() - started)
            return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Align vocal WAV with TXT/JSON lyrics on CUDA or CPU")
    parser.add_argument("audio", type=Path)
    parser.add_argument("lyrics", type=Path)
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument("--chunk-seconds", type=float, default=20.0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                        help="Model inference device (default: auto); CTC alignment runs on CPU")
    parser.add_argument("--offline", action="store_true", help="Use cached model files only")
    args = parser.parse_args()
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


def _convert_state_dict(raw: dict[str, Any]) -> dict[str, Any]:
    """fairseq2 wav2vec2 파라미터 이름을 ``Wav2Vec2ForCTC`` 파라미터 이름으로 바꾼다."""

    converted: dict[str, Any] = {}
    for key, tensor in raw.items():
        match = re.match(r"encoder_frontend\.feature_extractor\.layers\.(\d+)\.(.*)", key)
        if match:
            converted[
                f"wav2vec2.feature_extractor.conv_layers.{match.group(1)}.{match.group(2)}"
            ] = tensor
            continue
        if key.startswith("encoder_frontend.post_extract_layer_norm."):
            converted["wav2vec2.feature_projection.layer_norm." + key.rsplit(".", 1)[1]] = tensor
            continue
        if key.startswith("encoder_frontend.model_dim_proj."):
            converted["wav2vec2.feature_projection.projection." + key.rsplit(".", 1)[1]] = tensor
            continue
        if key.startswith("encoder_frontend.pos_encoder.conv."):
            suffix = {
                "bias": "bias",
                "weight_g": "parametrizations.weight.original0",
                "weight_v": "parametrizations.weight.original1",
            }[key.rsplit(".", 1)[1]]
            converted["wav2vec2.encoder.pos_conv_embed.conv." + suffix] = tensor
            continue
        match = re.match(r"encoder\.layers\.(\d+)\.(.*)", key)
        if match:
            rest = (
                match.group(2)
                .replace("self_attn_layer_norm.", "layer_norm.")
                .replace("self_attn.output_proj.", "attention.out_proj.")
                .replace("self_attn.", "attention.")
                .replace("ffn_layer_norm.", "final_layer_norm.")
                .replace("ffn.inner_proj.", "feed_forward.intermediate_dense.")
                .replace("ffn.output_proj.", "feed_forward.output_dense.")
            )
            converted[f"wav2vec2.encoder.layers.{match.group(1)}.{rest}"] = tensor
            continue
        if key.startswith("encoder.layer_norm."):
            converted["wav2vec2.encoder.layer_norm." + key.rsplit(".", 1)[1]] = tensor
            continue
        if key.startswith("final_proj."):
            converted["lm_head." + key.rsplit(".", 1)[1]] = tensor
            continue
        raise KeyError(f"unmapped omniASR checkpoint parameter: {key}")
    return converted


if __name__ == "__main__":
    main()
