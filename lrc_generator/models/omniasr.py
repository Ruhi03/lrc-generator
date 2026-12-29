"""OmniASR model loading and overlapping chunk inference.

Attribution: adapted model conversion/configuration from Everyric2 by onpe,
Copyright 2026 onpe, Apache-2.0. See third_party/LICENSE-Everyric2.txt and NOTICE.
Source: https://github.com/onpe5679/Everyric2/blob/master/everyric2/alignment/omniasr_engine.py
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..errors import InvalidAudio
from .converter import convert_state_dict

if TYPE_CHECKING:
    from torch import Tensor
    from transformers import Wav2Vec2ForCTC


@dataclass
class OmniASR:
    network: Wav2Vec2ForCTC
    vocab: dict[str, int]
    device: str

    MODEL_ID = "facebook/omniASR-CTC-300M"
    SAMPLE_RATE = 16000
    STRIDE = 320
    RECEPTIVE_FIELD = 400

    @classmethod
    def load(cls, *, device: str, revision: str, local_files_only: bool) -> OmniASR:
        import torch
        import sentencepiece as spm
        from huggingface_hub import hf_hub_download
        from transformers import Wav2Vec2Config, Wav2Vec2ForCTC

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; check GPU access or use device='cpu'")
        started = time.perf_counter()

        def download(filename: str) -> str:
            return hf_hub_download(cls.MODEL_ID, filename, revision=revision,
                                   local_files_only=local_files_only)

        logging.info("Loading %s (first use may download model files)", cls.MODEL_ID)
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
        missing, unexpected = model.load_state_dict(convert_state_dict(raw["model"]), strict=False)
        if unexpected or set(missing) - {"wav2vec2.masked_spec_embed"}:
            raise RuntimeError(f"Checkpoint mismatch: missing={missing}, unexpected={unexpected}")
        model.to(device).eval()
        logging.info("Model ready on %s in %.2fs (includes download if needed)",
                     device, time.perf_counter() - started)
        return cls(model, vocab, device)

    def infer(self, waveform: Tensor, columns: list[int], *, chunk_seconds: float) -> tuple[Tensor, Tensor]:
        import torch

        # Keep only target columns + blank, preserving original log probabilities.
        # Model forward is bounded; CTC DP does not allocate a full multilingual vocab.
        core = round(chunk_seconds * self.SAMPLE_RATE / self.STRIDE) * self.STRIDE
        context = 2 * self.SAMPLE_RATE  # 2 seconds on both sides, aligned to stride.
        n = waveform.numel()
        pieces, times = [], []
        with torch.inference_mode():
            for left in range(0, n, core):
                right = min(left + core, n)
                start, end = max(0, left - context), min(n, right + context)
                chunk = waveform[start:end].to(self.device)
                if chunk.numel() < self.RECEPTIVE_FIELD:
                    continue
                chunk = (chunk - chunk.mean()) / torch.sqrt(chunk.var(unbiased=False) + 1e-7)
                logits = self.network(chunk.unsqueeze(0)).logits.float()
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
            raise InvalidAudio("Audio is too short to analyze")
        return torch.cat(pieces, dim=1), torch.cat(times)
