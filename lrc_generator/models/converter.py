"""OmniASR checkpoint conversion.

Attribution: adapted model conversion/configuration from Everyric2 by onpe,
Copyright 2026 onpe, Apache-2.0. See third_party/LICENSE-Everyric2.txt and NOTICE.
Source: https://github.com/onpe5679/Everyric2/blob/master/everyric2/alignment/omniasr_engine.py
"""

import re
from typing import Any


def convert_state_dict(raw: dict[str, Any]) -> dict[str, Any]:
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
