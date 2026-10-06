"""Row-major INT4 fake-quantized embedding lookup for N64-native F2."""

from __future__ import annotations

import math

import mlx.core as mx

from f2_fake_quant import _ste


def fake_quantize_embedding_lookup_observed(
    weight: mx.array,
    token_ids: mx.array,
) -> mx.array:
    """Lookup and fake-quantize only selected embedding rows.

    Embeddings use the architecture's separate row-major format, not the
    eight-row shared-exponent dense-matrix format. Each selected row has its
    own observed scale encoded as a positive Q15 mantissa plus signed exponent
    before applying the INT4 codebook [-8, +7].
    """
    if weight.ndim != 2 or weight.shape[0] == 0 or weight.shape[1] == 0:
        raise ValueError("embedding weight must be a non-empty matrix")

    rows = weight[token_ids]
    positive_scale = mx.max(mx.maximum(rows, 0.0), axis=-1) / 7.0
    negative_scale = mx.max(mx.maximum(-rows, 0.0), axis=-1) / 8.0
    desired = mx.maximum(positive_scale, negative_scale)
    desired = mx.maximum(desired, mx.array(2.0 ** -30, dtype=rows.dtype))
    desired = mx.stop_gradient(desired)

    exponent = mx.floor(mx.log2(desired)) + 1.0
    unit = mx.exp(exponent * math.log(2.0)) / 32768.0
    mantissa = mx.clip(mx.floor(desired / unit + 0.5), 1.0, 32767.0)
    scale = mx.stop_gradient(mantissa * unit)[..., None]

    codes = mx.floor(rows / scale + 0.5)
    codes = mx.clip(codes, -8, 7)
    quantized = codes * scale
    return _ste(rows, quantized)
