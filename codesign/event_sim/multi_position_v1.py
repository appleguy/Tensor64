"""Opt-in multi-position and loop-reuse pricing for Tick.

This sidecar never changes the calibrated predictor, frozen files, or held-out
registry. It prices one shared-weight RSP stage from measured kernel anchors,
can attach a verify-and-accept expectation, and can run the existing Tick event
engine over an explicit MoE/SD8 loop sweep. Its optional Champion IO screen
prices the per-layer expert union and M independent Engram SD8 requests;
unmeasured service work stays separate from RSP busy time.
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

# Champion IO geometry from the physical-accounting audit. These are explicit
# byte/event terms, not fields in the calibrated M-position Tick event graph.
CHAMPION_SHARED_WEIGHT_BYTES = 8_751_360
CHAMPION_RANK128_HEAD_BYTES = 1_089_792
CHAMPION_INPUT_ROW_BYTES_PER_POSITION = 272
CHAMPION_ROUTED_LAYERS = 10
CHAMPION_EXPERTS = 10
CHAMPION_EXPERT_BANK_BYTES = 495_360
CHAMPION_ENGRAM_SECTORS_PER_POSITION = 8
SD_SECTOR_BYTES = 512
CHAMPION_SD8_TICKS_PER_POSITION = 346_900  # SIM-TICK eight-sector stand-in
CHAMPION_PI_PIPELINE_BYTES_PER_SEC = 11_700_000  # PHYS T64-Q1 double-buffered rate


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


def champion_io_price(positions: int, *,
                      routes_by_position: Sequence[Sequence[int]] | None = None,
                      rank_head_resident: bool = False,
                      pi_bytes_per_second: float = CHAMPION_PI_PIPELINE_BYTES_PER_SEC) -> dict:
    """Price Champion PI and Engram SD terms for one M-position verifier batch.

    If actual top-1 expert IDs are supplied, grouped PI traffic uses their
    per-layer union and the no-regroup case charges each selected bank again
    for each position. Without routes, grouped traffic is the expectation for
    independent uniform top-1 choices; the no-regroup case remains M traversals
    of the routed banks. Neither route model is a measured Champion trace.

    Shared weights and the streamed rank head are each charged once per batch;
    the proposed input embedding row and Engram SD reads are charged per
    position. SD service multiplies the existing aggregate SD8 stand-in event,
    not a separately calibrated one-sector event. PI service uses the declared
    physical pipeline-rate assumption, not a multi-position Tick event.
    """
    _positive_int(positions, "positions")
    if type(rank_head_resident) is not bool:
        raise ValueError("rank_head_resident must be a bool")
    if not math.isfinite(pi_bytes_per_second) or pi_bytes_per_second <= 0:
        raise ValueError("pi_bytes_per_second must be finite and positive")

    routed_layers = CHAMPION_ROUTED_LAYERS
    experts = CHAMPION_EXPERTS
    bank_bytes = CHAMPION_EXPERT_BANK_BYTES
    if routes_by_position is not None:
        if len(routes_by_position) != positions:
            raise ValueError("routes_by_position must have one row per candidate position")
        normalized: list[tuple[int, ...]] = []
        for row in routes_by_position:
            if len(row) != routed_layers:
                raise ValueError("each route row must have one top-1 expert per routed layer")
            route_row = tuple(row)
            if any(type(expert) is not int or not 0 <= expert < experts
                   for expert in route_row):
                raise ValueError("expert IDs must be integers in [0, 10)")
            normalized.append(route_row)
        union_count_by_layer = [
            len({row[layer] for row in normalized}) for layer in range(routed_layers)
        ]
        grouped_expert_bytes = sum(union_count_by_layer) * bank_bytes
        no_regroup_expert_bytes = positions * routed_layers * bank_bytes
        route_model = "observed route IDs supplied; exact per-layer union"
        union_counts: list[int | float] = union_count_by_layer
    else:
        expected_union_experts_per_layer = experts * (
            1.0 - (1.0 - 1.0 / experts) ** positions
        )
        grouped_expert_bytes = (
            routed_layers * bank_bytes * expected_union_experts_per_layer
        )
        no_regroup_expert_bytes = positions * routed_layers * bank_bytes
        route_model = "ANALYTIC expectation: independent uniform top-1 routes"
        union_counts = [expected_union_experts_per_layer] * routed_layers

    rank_head_pi_bytes = 0 if rank_head_resident else CHAMPION_RANK128_HEAD_BYTES
    fixed_batch_bytes = CHAMPION_SHARED_WEIGHT_BYTES + rank_head_pi_bytes
    per_position_input_bytes = positions * CHAMPION_INPUT_ROW_BYTES_PER_POSITION
    pi_bytes_grouped = fixed_batch_bytes + grouped_expert_bytes + per_position_input_bytes
    pi_bytes_no_regroup = fixed_batch_bytes + no_regroup_expert_bytes + per_position_input_bytes
    sd_sector_reads = positions * CHAMPION_ENGRAM_SECTORS_PER_POSITION
    sd_bytes = sd_sector_reads * SD_SECTOR_BYTES
    sd_ticks = positions * CHAMPION_SD8_TICKS_PER_POSITION
    sd_seconds = sd_ticks / COUNT_HZ

    def pi_seconds(byte_count: float) -> float:
        return byte_count / pi_bytes_per_second

    return {
        "positions_M": positions,
        "route_model": route_model,
        "expected_or_observed_union_experts_by_layer": union_counts,
        "PI_bytes": {
            "shared_weights_once": CHAMPION_SHARED_WEIGHT_BYTES,
            "rank128_head_once": rank_head_pi_bytes,
            "rank128_head_resident": rank_head_resident,
            "input_rows_per_position": per_position_input_bytes,
            "routed_experts_grouped_union": round(grouped_expert_bytes),
            "routed_experts_no_regroup": no_regroup_expert_bytes,
            "grouped_union_total": round(pi_bytes_grouped),
            "no_regroup_total": pi_bytes_no_regroup,
        },
        "PI_service_seconds_at_declared_rate": {
            "bytes_per_second": pi_bytes_per_second,
            "grouped_union": pi_seconds(pi_bytes_grouped),
            "no_regroup": pi_seconds(pi_bytes_no_regroup),
            "evidence": "ANALYTIC bytes / MEASURED-PHYS T64-Q1 pipeline rate; not SIM-TICK",
        },
        "Engram_SD": {
            "sector_reads": sd_sector_reads,
            "sector_bytes": SD_SECTOR_BYTES,
            "bytes": sd_bytes,
            "service_ticks": sd_ticks,
            "service_seconds": sd_seconds,
            "service_evidence": "SIM-TICK SD8 aggregate stand-in multiplied by M; not real Engram-v2 timing",
        },
        "sd_ge_pi_service": {
            "grouped_union": sd_seconds >= pi_seconds(pi_bytes_grouped),
            "no_regroup": sd_seconds >= pi_seconds(pi_bytes_no_regroup),
        },
        "scope": "per verifier pass; excludes reloads, DMA alignment expansion, routing/scheduling work, and overlap",
    }


def champion_io_sweep(max_positions: int = 16) -> dict:
    """Return the analytical Champion IO sweep and SD/PI crossover points."""
    _positive_int(max_positions, "max_positions")

    def first_sd_dominance(pi_rate: float, *, rank_head_resident: bool = False) -> int | None:
        for positions in range(1, 100_001):
            row = champion_io_price(positions, rank_head_resident=rank_head_resident,
                                    pi_bytes_per_second=pi_rate)
            if row["sd_ge_pi_service"]["grouped_union"]:
                return positions
        return None

    fast_pi_rate = 19_460_000  # PHYS fast-PI sensitivity from the referenced audit
    return {
        "schema": "Champion multi-position IO pricing v1",
        "M_definition": "candidate positions in one target verification pass; normally d+1 with a bonus continuation",
        "formula": {
            "PI_grouped": "W_s + W_h + sum_l(E_l * |union_m S[m,l]|) + M*W_o",
            "PI_no_regroup": "W_s + W_h + sum_m sum_l(E_l * |S[m,l]|) + M*W_o",
            "SD_reads": "8*M sectors; 512*(8*M) bytes; Tick SD8 service = M*346900 COUNT ticks",
            "uniform_top1_expected_union_per_layer": "E * (1 - (1 - 1/E)^M)",
        },
        "constants": {
            "W_s_bytes": CHAMPION_SHARED_WEIGHT_BYTES,
            "W_h_bytes": CHAMPION_RANK128_HEAD_BYTES,
            "W_o_input_row_bytes_per_position": CHAMPION_INPUT_ROW_BYTES_PER_POSITION,
            "routed_layers": CHAMPION_ROUTED_LAYERS,
            "experts_per_layer": CHAMPION_EXPERTS,
            "expert_bank_bytes": CHAMPION_EXPERT_BANK_BYTES,
            "SD8_ticks_per_position": CHAMPION_SD8_TICKS_PER_POSITION,
            "pipeline_PI_rate_bytes_per_second": CHAMPION_PI_PIPELINE_BYTES_PER_SEC,
            "fast_PI_sensitivity_bytes_per_second": fast_pi_rate,
        },
        "first_M_SD_service_at_least_grouped_PI_service": {
            "pipeline_rate_streamed_head": first_sd_dominance(CHAMPION_PI_PIPELINE_BYTES_PER_SEC),
            "pipeline_rate_resident_head": first_sd_dominance(
                CHAMPION_PI_PIPELINE_BYTES_PER_SEC, rank_head_resident=True),
            "fast_PI_sensitivity_streamed_head": first_sd_dominance(fast_pi_rate),
            "fast_PI_sensitivity_resident_head": first_sd_dominance(
                fast_pi_rate, rank_head_resident=True),
            "no_regroup": None,
        },
        "rows": [champion_io_price(m) for m in range(1, max_positions + 1)],
        "route_warning": "No Champion route trace exists; the independent-uniform expectation is a scenario. Supply actual Mx10 top-1 expert IDs to price the exact union.",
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
    parser.add_argument("--champion-io-sweep", action="store_true",
                        help="price Champion multi-position PI expert-union and per-position Engram SD terms")
    args = parser.parse_args(argv)
    doc = {
        "schema": "Tensor64 Tick multi-position pricing v1",
        "position_reference": physical_reference_sweep(args.acceptance_probability),
        "loop_work": loop_work_sweep(),
        "disclaimer": "Opt-in sidecar; not a frozen prediction or registry entry. Acceptance is a supplied what-if, not measured Tensor64 data.",
    }
    if args.tick_loop_sweep:
        doc["tick_loop_sweep"] = tick_a2_loop_sweep()
    if args.champion_io_sweep:
        doc["champion_io_sweep"] = champion_io_sweep()
    print(json.dumps(doc, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
