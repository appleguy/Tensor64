"""Opt-in multi-position and loop-reuse pricing for Tick.

This sidecar never changes the calibrated predictor, frozen files, or held-out
registry. It prices one shared-weight RSP stage from measured kernel anchors,
can attach a verify-and-accept expectation, and can run the existing Tick event
engine over an explicit MoE/SD8 loop sweep. Unmeasured service work stays
separate from RSP busy time.
"""
from __future__ import annotations

import argparse
import json
import math
from typing import Iterable, Sequence


COUNT_HZ = 46_875_000
REFERENCE_MACS = 512 * 512
REFERENCE_BASE_TICKS = 94_929  # MEASURED-PHYS control_grouped 512x512
BASE_RATE_LOW = 108_000_000
BASE_RATE_HIGH = 134_000_000
BASE_RATE_POINT = 129_400_000
MARGINAL_RATE_LOW = 144_000_000
MARGINAL_RATE_HIGH = 173_000_000
MARGINAL_RATE_POINT = 160_000_000

GEMV_BODY_RATE = 120_662_000  # MEASURED-PHYS, source note cited in RESULT.md
GEMV_HEAD_RATE = 121_866_000  # MEASURED-PHYS, source note cited in RESULT.md


def _positive_int(value: int, name: str) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _nonnegative_int(value: int, name: str) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def _round_ticks(value: float) -> int:
    """Round positive tick estimates half-up, matching the preregistered table."""
    return math.floor(value + 0.5)


def acceptance_prefix_outputs(probabilities: Sequence[float]) -> float:
    """Expected target-correct outputs from a full verifier batch.

    Each p[j] is the conditional probability of accepting proposal j given
    that every earlier proposal was accepted. A rejection emits the target
    correction; accepting the full prefix emits one target continuation.
    """
    if not probabilities:
        raise ValueError("at least one proposal probability is required")
    prefix = 1.0
    outputs = 1.0
    for probability in probabilities:
        if (not isinstance(probability, (int, float)) or
                isinstance(probability, bool) or
                not 0.0 <= float(probability) <= 1.0):
            raise ValueError("acceptance probabilities must be in [0, 1]")
        prefix *= float(probability)
        outputs += prefix
    return outputs


def _probabilities(positions: int,
                   probabilities: float | Sequence[float] | None) -> tuple[float, ...] | None:
    if probabilities is None:
        return None
    if isinstance(probabilities, bool):
        raise ValueError("acceptance probabilities must be numeric values in [0, 1]")
    if isinstance(probabilities, (int, float)) and not isinstance(probabilities, bool):
        values = (float(probabilities),) * positions
    else:
        values = tuple(probabilities)  # type: ignore[arg-type]
    if len(values) != positions:
        raise ValueError("acceptance probability count must equal positions")
    # Use the public validator for range and type checks.
    acceptance_prefix_outputs(values)
    return tuple(float(x) for x in values)


def price_position_batch(*, base_ticks: float, marginal_ticks: float,
                         positions: int,
                         acceptance_probabilities: float | Sequence[float] | None = None,
                         base_tick_band: tuple[float, float] | None = None,
                         marginal_tick_band: tuple[float, float] | None = None,
                         base_evidence: str = "SIM-TICK",
                         marginal_evidence: str = "EXTRAPOLATED") -> dict:
    """Price a batch and its expected accepted outputs without changing Tick.

    `base_ticks` is the single-position RSP stage cost from Tick or a physical
    observation. `marginal_ticks` is the incremental cost for each extra
    position. The returned wall time is intentionally absent: this helper only
    prices RSP busy work and does not infer CPU, PI, SP-DMA, or overlap costs.
    """
    _positive_int(positions, "positions")
    if (not math.isfinite(base_ticks) or not math.isfinite(marginal_ticks) or
            base_ticks <= 0 or marginal_ticks < 0):
        raise ValueError("base_ticks must be positive and marginal_ticks non-negative")
    probs = _probabilities(positions, acceptance_probabilities)
    batch = base_ticks + (positions - 1) * marginal_ticks
    expected = acceptance_prefix_outputs(probs) if probs is not None else None
    out = {
        "positions": positions,
        "base_rsp_ticks": _round_ticks(base_ticks),
        "marginal_rsp_ticks_per_extra_position": _round_ticks(marginal_ticks),
        "batch_rsp_ticks": _round_ticks(batch),
        "rsp_ticks_per_position": _round_ticks(batch / positions),
        "acceptance_probabilities": list(probs) if probs is not None else None,
        "expected_target_correct_outputs": round(expected, 6) if expected is not None else None,
        "rsp_ticks_per_expected_output": _round_ticks(batch / expected) if expected is not None else None,
        "whole_token_wall_ticks": None,
        "evidence": "EXTRAPOLATED" if positions > 1 else base_evidence,
        "source_or_reason": (
            "single-position base from " + base_evidence + "; extra-position work from " +
            marginal_evidence + "; CPU, PI, SP-DMA and resource overlap not priced"
        ),
    }
    if base_tick_band is not None or marginal_tick_band is not None:
        if base_tick_band is None or marginal_tick_band is None:
            raise ValueError("both base and marginal bands are required")
        base_low, base_high = base_tick_band
        marginal_low, marginal_high = marginal_tick_band
        if min(base_low, marginal_low) < 0 or base_high < base_low or marginal_high < marginal_low:
            raise ValueError("tick bands must be ordered and non-negative")
        batch_low = base_low + (positions - 1) * marginal_low
        batch_high = base_high + (positions - 1) * marginal_high
        out["batch_rsp_tick_band"] = [_round_ticks(batch_low), _round_ticks(batch_high)]
        out["rsp_ticks_per_position_band"] = [
            _round_ticks(batch_low / positions), _round_ticks(batch_high / positions)
        ]
        out["rsp_ticks_per_expected_output_band"] = (
            [_round_ticks(batch_low / expected), _round_ticks(batch_high / expected)]
            if expected is not None else None
        )
        out["band_kind"] = "source-derived arithmetic envelope, not a confidence interval"
    return out


def physical_reference_sweep(acceptance_probability: float | None = None) -> list[dict]:
    """Return the pre-registered M=1..16 single-GEMV reference sweep."""
    base_low = REFERENCE_MACS * COUNT_HZ / BASE_RATE_HIGH
    base_high = REFERENCE_MACS * COUNT_HZ / BASE_RATE_LOW
    marginal_low = REFERENCE_MACS * COUNT_HZ / MARGINAL_RATE_HIGH
    marginal_high = REFERENCE_MACS * COUNT_HZ / MARGINAL_RATE_LOW
    rows = []
    for positions in range(1, 17):
        rows.append(price_position_batch(
            base_ticks=REFERENCE_BASE_TICKS,
            marginal_ticks=REFERENCE_MACS * COUNT_HZ / MARGINAL_RATE_POINT,
            positions=positions,
            acceptance_probabilities=acceptance_probability,
            base_tick_band=(base_low, base_high),
            marginal_tick_band=(marginal_low, marginal_high),
            base_evidence="MEASURED-PHYS",
            marginal_evidence="MEASURED-PHYS tile marginal slope",
        ))
    return rows


def rsp_work_per_loop(loops: int) -> dict:
    """ANALYTIC RSP MAC work for the preregistered MoE+Engram candidate.

    Ten block invocations are held fixed per pass. K/V work occurs only on
    the first loop per `kv_share_loops=true`; the rank-128 16K head is counted
    once. Engram, router CPU, norm, softmax and service times are out of scope.
    """
    _positive_int(loops, "loops")
    hidden, kv_width = 512, 2 * 64
    groups, layers_per_group = 5, 2
    shared_ffn, expert_ffn = 704, 640
    first_loop_per_block = (
        2 * hidden * hidden + 2 * hidden * kv_width +
        3 * hidden * shared_ffn + 3 * hidden * expert_ffn
    )
    repeated_loop_per_block = (
        2 * hidden * hidden + 3 * hidden * shared_ffn +
        3 * hidden * expert_ffn
    )
    head_macs = hidden * 128 + 16_384 * 128
    block_count = groups * layers_per_group
    trunk_macs = block_count * (first_loop_per_block + (loops - 1) * repeated_loop_per_block)
    total_macs = trunk_macs + head_macs
    point_ticks = (trunk_macs * COUNT_HZ / GEMV_BODY_RATE +
                   head_macs * COUNT_HZ / GEMV_HEAD_RATE)
    # Envelope is inherited from the promoted kernel; it is not a CI and it
    # does not add uncertainty for the unmatched shapes or omitted operations.
    low_ticks = total_macs * COUNT_HZ / 134_000_000
    high_ticks = total_macs * COUNT_HZ / 108_000_000
    return {
        "loops": loops,
        "effective_block_invocations": block_count * loops,
        "first_loop_macs_per_block": first_loop_per_block,
        "later_loop_macs_per_block": repeated_loop_per_block,
        "trunk_rsp_macs_per_token": trunk_macs,
        "rank128_16k_head_macs": head_macs,
        "counted_rsp_macs_per_token": total_macs,
        "rsp_work_ticks_point": _round_ticks(point_ticks),
        "rsp_work_ticks_band": [_round_ticks(low_ticks), _round_ticks(high_ticks)],
        "evidence": "ANALYTIC",
        "source_or_reason": (
            "MAC geometry multiplied by MEASURED-PHYS GEMV rates; not whole-token time, "
            "and omits Engram, router, norm, softmax, PI, SD, SP-DMA and overlap"
        ),
    }


def loop_work_sweep(loops: Iterable[int] = (1, 2, 3, 4)) -> list[dict]:
    rows = [rsp_work_per_loop(value) for value in loops]
    if not rows:
        raise ValueError("at least one loop count is required")
    return rows


def resident_loop_ledger(*, loops: int, core_weight_bytes: int,
                         sp_dma_bytes_per_loop: int | None,
                         core_lifetime: str) -> dict:
    """Separate cartridge reuse from repeated RDRAM-to-DMEM and RSP work.

    `core_lifetime` is `streamed` (reload each loop), `per_token` (load once
    for this token's loops), or `pinned` (load once before steady state and
    retain in RDRAM across tokens). PI and SP service durations remain unknown.
    """
    _positive_int(loops, "loops")
    _nonnegative_int(core_weight_bytes, "core_weight_bytes")
    if sp_dma_bytes_per_loop is not None:
        _nonnegative_int(sp_dma_bytes_per_loop, "sp_dma_bytes_per_loop")
    if core_lifetime not in ("streamed", "per_token", "pinned"):
        raise ValueError("core_lifetime must be streamed, per_token, or pinned")
    if core_lifetime == "streamed":
        cart_bytes_per_token = core_weight_bytes * loops
        initial_load_bytes = 0
    elif core_lifetime == "per_token":
        cart_bytes_per_token = core_weight_bytes
        initial_load_bytes = 0
    else:
        cart_bytes_per_token = 0
        initial_load_bytes = core_weight_bytes
    return {
        "loops": loops,
        "core_lifetime": core_lifetime,
        "cartridge_weight_bytes_per_token": cart_bytes_per_token,
        "one_time_initial_cartridge_load_bytes": initial_load_bytes,
        "rdram_to_rsp_dma_bytes_per_token": (
            None if sp_dma_bytes_per_loop is None else sp_dma_bytes_per_loop * loops
        ),
        "rsp_compute_repeats": loops,
        "PI_service_ticks": None,
        "SP_DMA_service_ticks": None,
        "whole_token_wall_ticks": None,
        "evidence": "ANALYTIC",
        "source_or_reason": (
            "cartridge residency changes PI payload only; repeated loops retain compute and "
            "RDRAM-to-DMEM movement unless a measured tile-reuse schedule is supplied"
        ),
    }


def rsp_busy_ticks_per_token(prediction) -> float:
    """Extract steady-window RSP busy ticks/token from a Tick Prediction."""
    if len(prediction.token_starts) < 4:
        raise ValueError("Tick prediction needs four token starts for a steady window")
    start, stop = prediction.token_starts[1], prediction.token_starts[3]
    if stop <= start:
        raise ValueError("Tick prediction token window is not increasing")
    busy = sum(max(0, min(end, stop) - max(begin, start))
               for kind, begin, end, _ in prediction.operation_spans
               if kind == "rsp")
    return busy / 2.0


def price_tick_prediction(prediction, positions: int,
                          acceptance_probabilities: float | Sequence[float] | None = None) -> dict:
    """Apply the measured marginal-slope prior to an existing Tick RSP window."""
    base = rsp_busy_ticks_per_token(prediction)
    marginal_ratio = BASE_RATE_POINT / MARGINAL_RATE_POINT
    low_ratio = BASE_RATE_POINT / MARGINAL_RATE_HIGH
    high_ratio = BASE_RATE_POINT / MARGINAL_RATE_LOW
    return price_position_batch(
        base_ticks=base,
        marginal_ticks=base * marginal_ratio,
        positions=positions,
        acceptance_probabilities=acceptance_probabilities,
        base_tick_band=(base, base),
        marginal_tick_band=(base * low_ratio, base * high_ratio),
        base_evidence="SIM-TICK",
        marginal_evidence="MEASURED-PHYS marginal slope transferred to Tick stage",
    )


def tick_a2_loop_sweep() -> dict:
    """Run the opt-in G5xL2 MoE+SD8 Tick event graph for R=1..4.

    The optional factor-128 transform fixes the 16K head. Existing A2 P1/P2
    calibration supplies only the stand-in eight-sector Engram/SD path. This
    function reads SHA-verified calibration, writes no artifacts, and does not
    upgrade the result to real-Engram or physical evidence.
    """
    from .predict import VerifiedInputs, metrics_from_run
    from .resim import TokenSim
    from .router_extension import RouterPlacement, router_calibration
    from .shape_generator import generate
    from .vocab_whatif import vocab_transform

    inputs = VerifiedInputs()
    p1 = inputs.get("p5_steady", "P1")
    p2 = inputs.get("p5_steady", "P2")
    raw = inputs.get("p5_sd8_hold_steady", "P1")
    rank128_16k = vocab_transform(16_384, "factor128", "linear")(raw)
    rows = []
    for loops in (1, 2, 3, 4):
        # Re-derive the router anchor on the generated loop shape. Reusing the
        # R2 event ordinals on R1/R3/R4 shifts the router seam and can strand
        # the final token behind an unstarted route.
        p1_loop = generate(p1, groups=5, loops=loops)
        p2_loop = generate(p2, groups=5, loops=loops)
        router = router_calibration(p1_loop, p2_loop)
        calibration = generate(rank128_16k, groups=5, loops=loops)
        extension = RouterPlacement(router, "defer")
        model = TokenSim(calibration, "hold", stage_check=False,
                         extension=extension, groups=5, loops=loops)
        prediction = model.run()
        metrics = metrics_from_run(prediction, model)
        rows.append({"loops": loops, **metrics,
                     "rsp_busy_ticks_per_token": _round_ticks(metrics["RSP_busy_ms"] * 46_875),
                     "evidence": "SIM-TICK / EXTRAPOLATED",
                     "scope": "A2 MoE + SD8 stand-in, rank-128 16K head transform; real Engram timing absent"})
    return {
        "schema": "Tick opt-in A2 loop sweep v1",
        "configuration": {
            "groups": 5, "layers_per_group": 2, "loops": [1, 2, 3, 4],
            "moe_shared": 704, "experts": 10, "expert_ffn": 640, "top_k": 1,
            "engram": "eight-sector SD timing stand-in; requested v2 geometry held separately",
            "engram_v2_geometry": {
                "rows": [1_179_648, 1_966_080], "heads": 4, "d_head": 64,
                "orders": [2, 3], "table_bits": 4,
            },
            "vocab": 16_384, "head": "rank-128 factorised output transform",
            "input_embedding": "separate 272-byte row; PI/CPU input cost not modeled",
            "PI": "control",
        },
        "rows": rows,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Opt-in Tick multi-position and loop pricing")
    parser.add_argument("--acceptance-probability", type=float,
                        help="uniform what-if p for every proposal; omitted means no acceptance claim")
    parser.add_argument("--tick-loop-sweep", action="store_true",
                        help="run the read-only A2 MoE+SD8 Tick event sweep for loops 1..4")
    args = parser.parse_args(argv)
    doc = {
        "schema": "Tensor64 Tick multi-position pricing v1",
        "position_reference": physical_reference_sweep(args.acceptance_probability),
        "loop_work": loop_work_sweep(),
        "disclaimer": "Opt-in sidecar; not a frozen prediction or registry entry. Acceptance is a supplied what-if, not measured Tensor64 data.",
    }
    if args.tick_loop_sweep:
        doc["tick_loop_sweep"] = tick_a2_loop_sweep()
    print(json.dumps(doc, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
