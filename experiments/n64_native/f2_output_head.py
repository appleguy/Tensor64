"""Target-numerics fake-quant composition for the N64-native F2 output head."""

from __future__ import annotations

import mlx.core as mx

from f2_dense_quant import fake_quantized_linear_observed
from f2_fake_quant import fake_quantize_activation
from f2_tile_quantization import fake_quantize_tile_from_scales


def _quantize_int4_matrix(
    weights: mx.array, row_scales: tuple[float, ...]
) -> mx.array:
    if weights.ndim != 2 or weights.shape[0] == 0 or weights.shape[0] % 8:
        raise ValueError("target INT4 matrix rows must be a non-empty multiple of eight")
    if len(row_scales) != weights.shape[0]:
        raise ValueError("row_scales must match matrix output rows")

    tiles = []
    for start in range(0, weights.shape[0], 8):
        quantized, _, _ = fake_quantize_tile_from_scales(
            weights[start : start + 8],
            tuple(row_scales[start : start + 8]),
            4,
        )
        tiles.append(quantized)
    return mx.concatenate(tiles, axis=0)




def fake_quantize_output_head_observed(
    x: mx.array,
    head_u_weight: mx.array,
    head_v_weight: mx.array,
) -> mx.array:
    """Compose the F2 INT4 U/V head using observed target metadata.

    U and V use the candidate-exact eight-row shared-exponent INT4 observer,
    the rank bottleneck is requantized, and logits intentionally leave the
    final activation codebook unquantized.
    """
    if head_u_weight.ndim != 2 or head_v_weight.ndim != 2:
        raise ValueError("head weights must be matrices")
    if x.ndim < 1 or x.shape[-1] != head_u_weight.shape[1]:
        raise ValueError("head input width does not match U columns")
    if head_u_weight.shape[0] != head_v_weight.shape[1]:
        raise ValueError("head U rows must match V columns")

    bottleneck = fake_quantized_linear_observed(
        x,
        head_u_weight,
        4,
        requantize_output=True,
    )
    return fake_quantized_linear_observed(
        bottleneck,
        head_v_weight,
        4,
        requantize_output=False,
    )

def fake_quantize_output_head(
    x: mx.array,
    head_u_weight: mx.array,
    head_v_weight: mx.array,
    head_u_row_scales: tuple[float, ...],
    head_v_row_scales: tuple[float, ...],
    intermediate_exponent: int,
) -> mx.array:
    """Apply the untied INT4 U/V head with an explicit quantized bottleneck.

    No bias parameters are accepted by this contract. The U and V matrices are
    independently fake-quantized with the target eight-row shared-exponent
    metadata, and the rank bottleneck is requantized to the activation codebook
    before the resident V projection produces real-valued logits.
    """
    if x.ndim < 1:
        raise ValueError("head input must have at least one dimension")
    if head_u_weight.ndim != 2 or head_v_weight.ndim != 2:
        raise ValueError("head weights must be matrices")
    if x.shape[-1] != head_u_weight.shape[1]:
        raise ValueError("head input width does not match U columns")
    if head_u_weight.shape[0] != head_v_weight.shape[1]:
        raise ValueError("head U rows must match V columns")

    quantized_u = _quantize_int4_matrix(head_u_weight, head_u_row_scales)
    quantized_v = _quantize_int4_matrix(head_v_weight, head_v_row_scales)
    bottleneck = mx.matmul(x, quantized_u.T)
    bottleneck = fake_quantize_activation(bottleneck, intermediate_exponent)
    return mx.matmul(bottleneck, quantized_v.T)
