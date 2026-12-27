"""Physical padded Q8 resident-band service in a streamed v6 tied head."""

from math import ceil
from statistics import mean

from .projection_tick import PI_SETUP_US, TICK_HZ
from .q8_head_band import BLOCK, CALLS, COLUMNS, LANES, PI_LIMIT, ROWS, WEIGHT_BYTES

VOCAB = 32_000
BANDS = VOCAB // ROWS
ARMS = {"live_pos_fp16": 2, "live_fp32": 4}
STAGES = ("setup", "sp_in", "run_wait", "sp_out", "reduce", "winner")


def resident_costs(result, *, break_control=False):
    """Use the verifier's padded passes, retaining measured phase boundaries."""
    prep = result["vector_prep"]
    passes = result["padded_passes"]
    if (len(passes) != 24 or prep["total"] != prep["quant"] + prep["writeback"]
            or bool(result.get("break_control")) != break_control):
        raise ValueError("expected a verified padded capture result")
    arms = {}
    for arm in ARMS:
        samples = [row for row in passes if row["arm"] == arm]
        if break_control:
            for flag in (1, 0):
                group = [row for row in samples if row["intr_break"] == flag]
                mode = "interrupt_enabled_control" if flag else "polling_only"
                arms[f"{arm}_intr{flag}"] = dict(_arm_costs(group), layout=arm,
                                              break_mode=mode)
        else:
            arms[arm] = _arm_costs(samples)
    return {"vector_prep": prep, "arms": arms}


def _arm_costs(samples):
    if len(samples) != 6 or any(
        row["band_total"] != sum(row[key] for key in STAGES) for row in samples
    ):
        raise ValueError("expected six closing padded passes per head arm")
    means = {key: mean(row[key] for row in samples) for key in (*STAGES, "band_total")}
    return {"mean_count": means, "sample_total_count": [s["band_total"] for s in samples]}


def streamed_head(arm, band_count, prep_count, pi_mb_s, *, global_merge_count=None):
    """Bounds on priced head service, with one whole resident band at a time."""
    scale_width = ARMS[arm]
    if global_merge_count is not None and (type(global_merge_count) is not int or global_merge_count < 0):
        raise ValueError("global merge must be a nonnegative whole-head Count")

    weights = CALLS * WEIGHT_BYTES
    scales = ROWS * (COLUMNS // BLOCK) * scale_width
    requests = ceil(weights / PI_LIMIT) + ceil(scales / PI_LIMIT)
    embedding_bytes = LANES * COLUMNS + LANES * (COLUMNS // BLOCK) * scale_width

    def pi_ticks(size, requests):
        return ceil((size / pi_mb_s + requests * PI_SETUP_US) * TICK_HZ / 1e6)

    pi_count = pi_ticks(weights + scales, requests)
    common = prep_count + (global_merge_count or 0)
    return {
        "bands": BANDS,
        "band_pi_bytes": weights + scales,
        "band_pi_requests": requests,
        "band_pi_count": pi_count,
        "band_resident_count": band_count,
        "embedding_group_bytes": embedding_bytes,
        "embedding_pi_count": pi_ticks(embedding_bytes, 2),
        "global_merge_candidates": BANDS,
        "global_merge_count": global_merge_count,
        "serial_head_count": common + BANDS * (pi_count + band_count),
        "ideal_overlap_head_count": common + pi_count + band_count
        + (BANDS - 1) * max(pi_count, band_count),
        "ideal_pipeline_limit": "resident" if band_count > pi_count else "pi",
    }
