"""Tick model of a resident 128x768 pre-interleaved Q8_0 tied-head band."""

from math import ceil, isfinite

from ..tick_e2e.sp_dma_count_spin import PARAMETERS, estimate_count
from .projection_tick import PI_MB_S, PI_SETUP_US, TICK_HZ, W8_MMAC_S
from .resource_dag import Task, schedule_tasks

ROWS, COLUMNS = 128, 768
LANES, BLOCK, BLOCKS_PER_CALL = 8, 32, 8
CALLS = (ROWS // LANES) * (COLUMNS // BLOCK // BLOCKS_PER_CALL)
ACT_BYTES = BLOCKS_PER_CALL * BLOCK * 2
WEIGHT_BYTES = BLOCKS_PER_CALL * BLOCK * LANES
OUTPUT_BYTES = BLOCKS_PER_CALL * LANES * 2 * 2
SCALE_BYTES = ROWS * (COLUMNS // BLOCK) * 2
BAND_BYTES = CALLS * WEIGHT_BYTES + SCALE_BYTES
PI_LIMIT = 64 * 1024
TARGET_TICKS = ceil(ROWS * COLUMNS * TICK_HZ / (W8_MMAC_S * 1e6))
BAND_CPU = ("quantize", "activation_writeback", "winner")
CALL_CPU = ("activation_copy", "weight_copy", "output_cache", "controller",
            "scale_and_reduce")
CPU_TERMS = BAND_CPU + CALL_CPU


def layout():
    """Offsets in the DMEM call and traffic at each memory boundary."""
    weights = CALLS * WEIGHT_BYTES
    return {
        "shape": (ROWS, COLUMNS), "calls": CALLS,
        "call_order": ("row_group", "k_slab"),
        "weight_order": ("block", "column", "lane"),
        "plane_alignment": 16,
        "scale_order": ("tile", "block", "lane"),
        "scale_encoding": "CPU big-endian FP16 per row and block",
        "scale_bytes_per_call": SCALE_BYTES // CALLS,
        "dmem": {"activation": (0, ACT_BYTES), "weight": (ACT_BYTES, WEIGHT_BYTES),
                 "output": (ACT_BYTES + WEIGHT_BYTES, OUTPUT_BYTES)},
        "band_bytes": BAND_BYTES, "weight_bytes": weights, "scale_bytes": SCALE_BYTES,
        "unique_activation_bytes": COLUMNS * 2,
        "activation_dma_bytes": CALLS * ACT_BYTES,
        "output_dma_bytes": CALLS * OUTPUT_BYTES,
        "pi_contiguous_requests": ceil(BAND_BYTES / PI_LIMIT),
        "pi_separate_requests": ceil(weights / PI_LIMIT) + ceil(SCALE_BYTES / PI_LIMIT),
        "export_conversion_once_bytes": BAND_BYTES,
        "tied_embedding_raw_row_bytes": COLUMNS // BLOCK * 34,
        "tied_embedding_interleaved_group_bytes": (COLUMNS // BLOCK // BLOCKS_PER_CALL)
        * (WEIGHT_BYTES + SCALE_BYTES // CALLS),
        "runtime_weight_transposition_bytes": 0,
    }


def linked_cpu_issue_floors():
    """Per-stage Count floors for the linked nonzero fixture, at one IPC."""
    quantize = (7 + 16) * COLUMNS // 2
    scale_and_reduce = 32 * (BLOCKS_PER_CALL * LANES) // 2
    winner = 9 * (ROWS - 1) // 2
    return {"quantize": (quantize, quantize),
            "scale_and_reduce": (scale_and_reduce, scale_and_reduce),
            "winner": (winner, winner)}


def tuned_pi(*, separate_planes=False):
    """Price an optional serialized refill using the existing tuned PI proxy."""
    return PI_MB_S, PI_SETUP_US, separate_planes


def predict(rsp_cycles, cpu=None, *, pi=None):
    """Price the synchronous band. CPU ranges are Count ticks per scope.

    Quantize, activation writeback and winner are per band. Other CPU terms
    are per invocation. Omitted terms stay unpriced. The direct DMA layout
    defaults to zero remaining staging copies. Controller is the
    exposed residual outside DMA command/observation and RSP polling overlap.
    Charge output cache handling once, outside the DMA diagnostic envelope.
    Optional pi=(MB/s, setup_us, separate_planes) adds a serialized refill
    outside the resident interval. Omit pi when the parent already charges it.
    """
    cpu = {"activation_copy": (0, 0), "weight_copy": (0, 0)} | (cpu or {})
    if set(cpu).difference(CPU_TERMS):
        raise ValueError("unknown CPU service")
    for low, high in [rsp_cycles, *cpu.values()]:
        if not isfinite(low) or not isfinite(high) or not 0 <= low <= high:
            raise ValueError("expected ordered nonnegative service bounds")
    unpriced = [name for name in CPU_TERMS if name not in cpu]
    transfer = {
        "sp_activation": ("to_dmem", ACT_BYTES),
        "sp_weight": ("to_dmem", WEIGHT_BYTES),
        "sp_output": ("from_dmem", OUTPUT_BYTES),
    }
    dma = {}
    for name, (direction, size) in transfer.items():
        center = estimate_count(direction, size)
        residual = PARAMETERS["directions"][direction]["max_abs_midpoint_residual_count"]
        dma[name] = (max(0, center - residual), center + residual)

    card_ticks = 0
    if pi is not None:
        rate, setup, separate = pi
        if not isfinite(rate) or not isfinite(setup) or rate <= 0 or setup < 0:
            raise ValueError("invalid PI price")
        requests = layout()["pi_separate_requests" if separate else "pi_contiguous_requests"]
        card_ticks = ceil((BAND_BYTES / rate + requests * setup) * TICK_HZ / 1e6)

    def run(edge):
        resources = dict.fromkeys(("cpu", "rsp", "sp_dma"), 1)
        tasks = []

        def add(name, ticks, resource):
            parent = (tasks[-1].name,) if tasks else ()
            tasks.append(Task(name, ceil(ticks), (resource,), parent))

        add("quantize", cpu.get("quantize", (0, 0))[edge], "cpu")
        add("activation_writeback", cpu.get("activation_writeback", (0, 0))[edge], "cpu")
        for call in range(CALLS):
            for name in ("activation_copy", "weight_copy", "output_cache", "controller",
                         "sp_activation", "sp_weight", "rsp", "sp_output",
                         "scale_and_reduce"):
                if name in dma:
                    add(f"{call}.{name}", dma[name][edge], "sp_dma")
                elif name == "rsp":
                    add(f"{call}.{name}", rsp_cycles[edge] * 3 / 4, "rsp")
                else:
                    add(f"{call}.{name}", cpu.get(name, (0, 0))[edge], "cpu")
        add("winner", cpu.get("winner", (0, 0))[edge], "cpu")
        return schedule_tasks(tasks, resources)

    low, high = (run(edge) for edge in (0, 1))
    resident = (low.makespan_ticks, high.makespan_ticks)
    return {
        "evidence": "SIM-UNVALIDATED", "layout": layout(),
        "rsp_cycles_per_call": rsp_cycles, "dma_ticks_per_call": dma, "cpu_ticks": cpu,
        "unpriced_cpu": unpriced, "resident_subtotal_ticks": resident,
        "complete_resident_ticks": None if unpriced else resident,
        "resident_subtotal_ms": tuple(t * 1000 / TICK_HZ for t in resident),
        "target_ticks": TARGET_TICKS,
        "remaining_target_ticks": (TARGET_TICKS - resident[1], TARGET_TICKS - resident[0]),
        "external_pi_ticks": card_ticks,
        "serialized_with_pi_ticks": tuple(t + card_ticks for t in resident),
    }
