#!/usr/bin/env python3
"""ANALYTIC teacher-hours cost model: logit cache vs teacher-generated text.

Every input below is a labelled constant with its source; nothing here is a
measurement made by this script. Rates are HOST-GPU or EXTERNAL figures quoted
in repo notes (paths in INPUTS); the 4090 Base rates for Nemotron/Gemma caches
and for Qwen generation are UNKNOWN and are deliberately absent.
Placed from the queue-C "what to distill on" thread (zd 20261025-013150-61af).
"""
from __future__ import annotations
import json
import math

INPUTS = {
    "qwen35b_cache_positions_per_s": (1320.0, "HOST-GPU, lead-reported; 2026-10-24_teacher_selection_v3_tokenizer_n64_axes_v1.md line 61 (unit written 'tok/s')"),
    "qwen35b_3090_decode_tok_s": (98.45, "EXTERNAL family variant on a 3090; teacher_selection_v3_fresh_eval_report.md line 118"),
    "nemotron_4090_pp_tok_s": (9613.0, "EXTERNAL family quant; v3 report line 113"),
    "nemotron_4090_decode_tok_s": (224.7, "EXTERNAL family quant; v3 report line 113"),
    "gemma_4090_pp_tok_s": (9970.0, "EXTERNAL family quant; v3 report line 114"),
    "gemma_4090_decode_tok_s": (194.1, "EXTERNAL family quant; v3 report line 114"),
    "bytes_per_position_top32": (4 * 32 + 3, "ANALYTIC actual repo writer: uint16 student id + fp16 log prob per entry, fp16 tail, uint8 valid = 4k+3; kd_cache_v1.py lines 136 and 187-190"),
    "bytes_per_position_top32_teacher_id_alt": (32 * (4 + 2), "ANALYTIC alternative only (uint32 teacher id + fp16, no tail or valid); v3 report line 148; NOT what the writer stores"),
    "aligned_fraction_replay": (35_379_365 / 44_542_471, "REPO-MEASURED old Mac replay plan (8K student); 2026-10-23_teacher_cache_writer_v1.md line 11"),
}


def hours_cache(positions: float, rate: float) -> float:
    return positions / rate / 3600.0


def hours_generate(accepted_student_tokens: float, rate: float, tau: float = 1.0, yield_: float = 1.0) -> float:
    """tau = teacher-native tokens per accepted student token; yield_ = accepted/attempted."""
    return accepted_student_tokens * tau / yield_ / rate / 3600.0


def repo_bytes_per_position(k: int) -> int:
    """Array bytes per allocated position of the repo cache writer: uint16 ids + fp16 values (2 x 2k), fp16 tail, uint8 valid."""
    return 4 * k + 3


def payload_gb(positions: float, per_position: int = repo_bytes_per_position(32)) -> float:
    return positions * per_position / 1e9


def queries_for_valid(valid_target: float, aligned_fraction: float) -> float:
    return valid_target / aligned_fraction


def continuation_calls(accepted_tokens: float, continuation_native_tokens: int = 128) -> int:
    return math.ceil(accepted_tokens / continuation_native_tokens)


def table(n_student: float = 50e6, cache_fraction: float = 0.20, gen_fraction: float = 0.10) -> dict:
    v = {k: x[0] for k, x in INPUTS.items()}
    cached = n_student * cache_fraction
    gen = n_student * gen_fraction
    c = v["aligned_fraction_replay"]
    rate = v["qwen35b_cache_positions_per_s"]
    out = {
        "cached_positions": cached,
        "accepted_generated_student_tokens": gen,
        "qwen_cache_hours": hours_cache(cached, rate),
        "qwen_generate_3090_proxy_hours": hours_generate(gen, v["qwen35b_3090_decode_tok_s"]),
        "nemotron_generate_hours": hours_generate(gen, v["nemotron_4090_decode_tok_s"]),
        "gemma_generate_hours": hours_generate(gen, v["gemma_4090_decode_tok_s"]),
        "nemotron_generate_hours_yield_0_5": hours_generate(gen, v["nemotron_4090_decode_tok_s"], yield_=0.5),
        "gemma_generate_hours_yield_0_5": hours_generate(gen, v["gemma_4090_decode_tok_s"], yield_=0.5),
        "payload_gb_selected": payload_gb(cached),
        "valid_positions_at_replay_mask": cached * c,
        "queries_for_10m_valid": queries_for_valid(10e6, c),
        "hours_for_10m_valid": hours_cache(queries_for_valid(10e6, c), rate),
        "payload_gb_for_10m_valid": payload_gb(queries_for_valid(10e6, c)),
        "prompt_calls_128_tok": continuation_calls(gen),
        "prompt_tokens_256_prefix": continuation_calls(gen) * 256,
        "prompt_hours_nemotron_pp": continuation_calls(gen) * 256 / v["nemotron_4090_pp_tok_s"] / 3600.0,
        "prompt_hours_gemma_pp": continuation_calls(gen) * 256 / v["gemma_4090_pp_tok_s"] / 3600.0,
        # Coverage the report did NOT price: the repo's own KD design caches every labelled position.
        "qwen_cache_hours_full_coverage_n": hours_cache(n_student, rate),
        "qwen_cache_hours_41_6m": hours_cache(41.6e6, rate),
        "payload_gb_41_6m": payload_gb(41.6e6),
        "qwen_cache_hours_650m": hours_cache(650e6, rate),
        "payload_gb_650m": payload_gb(650e6),
        "payload_gb_41_6m_teacher_id_alt": payload_gb(41.6e6, 192),
        "payload_gb_650m_teacher_id_alt": payload_gb(650e6, 192),
        "amortized_hours_per_seed_3_seeds": hours_cache(cached, rate) / 3,
    }
    return out


if __name__ == "__main__":
    print(json.dumps({"inputs": {k: list(x) for k, x in INPUTS.items()}, "table": table()}, indent=1, sort_keys=True))
