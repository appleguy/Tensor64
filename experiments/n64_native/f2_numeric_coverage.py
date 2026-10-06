"""Fail-closed coverage ledger for N64-native F2 candidate-exact numerics."""

from __future__ import annotations

from typing import Iterable


REQUIRED_CONTRACTS = (
    "activation_block_float",
    "weight_int2_int4_codebooks",
    "weight_tile_shared_scale_metadata",
    "offset_binary_dot_correction",
    "sigmoid_q8_8_q15_lut",
    "recurrent_q14_q15_update",
    "attention_probability_q15_mass",
    "attention_value_int8_staging",
    "proposal_tanh_lut",
    "dense_fake_quant_model_integration",
    "kv_int8_quantization",
    "attention_score_q8_8",
    "softmax_exp_q15_lut",
    "norm_requantization",
    "residual_alignment_saturation",
    "output_head_target_numerics",
)

IMPLEMENTED_CONTRACTS = frozenset({
    "activation_block_float",
    "weight_int2_int4_codebooks",
    "weight_tile_shared_scale_metadata",
    "offset_binary_dot_correction",
    "sigmoid_q8_8_q15_lut",
    "recurrent_q14_q15_update",
    "attention_probability_q15_mass",
    "attention_value_int8_staging",
    "proposal_tanh_lut",
    "dense_fake_quant_model_integration",
    "kv_int8_quantization",
    "attention_score_q8_8",
    "softmax_exp_q15_lut",
    "norm_requantization",
    "residual_alignment_saturation",
    "output_head_target_numerics",
})


def numeric_coverage(implemented: Iterable[str] = IMPLEMENTED_CONTRACTS) -> dict:
    implemented_set = frozenset(implemented)
    required_set = frozenset(REQUIRED_CONTRACTS)
    unknown = sorted(implemented_set - required_set)
    if unknown:
        raise ValueError(f"unknown F2 numeric contracts: {unknown}")
    missing = [name for name in REQUIRED_CONTRACTS if name not in implemented_set]
    return {
        "required_count": len(REQUIRED_CONTRACTS),
        "implemented_count": len(implemented_set),
        "implemented": [name for name in REQUIRED_CONTRACTS if name in implemented_set],
        "missing": missing,
        "candidate_exact_ready": not missing,
    }
