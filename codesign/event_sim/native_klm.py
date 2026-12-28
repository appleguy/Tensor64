"""Compare KLM native bodies on one cached stream at 128 total tokens."""

from collections import Counter
from dataclasses import asdict, replace
import json
from math import ceil

from .projection_tick import CAPACITIES, PI_MB_S, PI_SETUP_US, TICK_HZ, W4_MMAC_S, W8_MMAC_S
from .resource_dag import schedule_tasks
from .scaled_graph import DenseShape, HEAD_DIM, LEXICAL_ROWS, WIDTH, footprint, graph
from .scaled_tick import MIB, MS, _metrics, program

CONTEXT = 128
ASSIGNED = 4100
ROWS = ceil(ASSIGNED / 128) * 128
HELD = 56 * MIB
SAVE_START = 64 * MIB - (128 << 10)
SPLIT = SAVE_START - MIB
STRICT = 7_597_480
SURFACE = 640 * 240 * 2
PAGE = 128 << 10
# One pair bank, three order-three banks and four order-four banks.
BANK_ROWS = (1 << 17,) + (1 << 15,) * 3 + (1 << 14,) * 4
RECIPES = {
    "S1": DenseShape(24, 1664, 64, ROWS),
    "S5": DenseShape(24, 1664, 32, ROWS),
    "S6": DenseShape(32, 1152, 32, ROWS),
}
PROPOSALS = {
    "S5_early4": replace(RECIPES["S5"], early_query_heads=4),
    "S6_early4": replace(RECIPES["S6"], early_query_heads=4),
    "S6_local64": replace(RECIPES["S6"], local_span=64),
}


def matrix_family(weight):
    if weight == "vocab":
        return "tied"
    if weight.startswith("lexical."):
        return "lexical"
    if ".ffn." in weight:
        return "ffn"
    return "attention"


def cart_layout(memory, shape, transfers):
    """Half-open cart offsets. Keep every lexical bank in a single extent."""
    high = memory["cart_image_budget_bytes"] > HELD
    offsets = {"program": [0, MIB]}
    start = MIB
    crossings = set()
    # Dense untied projections are stored once in the same order as the DMAs.
    for name, transfer in transfers.items():
        family = "head" if transfer["weight"] == "vocab" else "body"
        end = start + transfer["size"]
        if start // PAGE != (end - 1) // PAGE:
            crossings.add(name)
        offsets.setdefault(family, [start, end])[1] = end
        start = end
    end = start + memory["small_resident_parameters_fp32_bytes"]
    offsets["small"] = [start, end]
    assert sum(BANK_ROWS) == LEXICAL_ROWS
    for bank, rows in enumerate(BANK_ROWS):
        # S1 relocates only the four order-four banks beyond the 1 MiB USB window.
        start = 57 * MIB if high and bank == 4 else end
        end = start + rows * (shape.lexical + 2)
        offsets[f"bank{bank}"] = [start, end]
    assert sum(hi - lo for lo, hi in offsets.values()) == memory["cart_image_budget_bytes"]
    for lo, hi in offsets.values():
        if lo % 8 or hi % 8 or not (hi <= HELD or (57 * MIB <= lo and hi <= SAVE_START)):
            raise ValueError("cart region conflicts with USB, save or PI alignment")
    return dict(usb_mib=1 if high else 8, offsets=offsets, matrix_page_crossings=len(crossings)), crossings


def layout(shape):
    """Keep the tiled head and the hash vocabulary distinct. One tied table."""
    g = graph("S1", CONTEXT, dense=shape)
    mem = footprint("S1", CONTEXT, dense=shape)
    attention = [n["attrs"] for _, n in g.nodes(data=True) if n["op"] == "GroupedCausalAttention"]
    head = shape.vocab_rows * (WIDTH + 4)
    lookups = mem["embedding_w8_group_bytes_per_token"]
    cart = mem["cart_image_budget_bytes"]
    kv16 = mem["kv_bf16_bytes"]
    kv_delta = kv16 - mem["kv_int8_fp16_scales_bytes"]
    result = dict(shape=asdict(shape), memory=mem, held_free=HELD - cart,
                  split_free=SPLIT - cart, kv16_bytes=kv16,
                  qk_av_macs=2 * sum(a["span"] * a["heads"] * HEAD_DIM for a in attention),
                  gate_macs=WIDTH * sum(a["heads"] for a in attention),
                  spans=dict(Counter(a["span"] for a in attention)))
    placements = []
    for ring_kib, pinned in ((1024, False), (512, False), (1024, True)):
        transfers = {}
        tasks, info = program(g, mem, staging_bytes=ring_kib << 10, pinned=pinned,
                              transfers=transfers)
        plan = schedule_tasks(tasks, CAPACITIES)
        ram = info["rdram_bytes"]
        row = dict(ring_kib=ring_kib, pinned=pinned, pi_bytes=info["pi_bytes"],
                   rdram_bytes=ram, kv16_rdram=ram + kv_delta,
                   double_surface_strict_free=STRICT - ram - SURFACE,
                   kv16_double_surface_strict_free=STRICT - ram - SURFACE - kv_delta,
                   cold_head_bytes=head if pinned else 0, **_metrics(plan))
        placements.append(row)
        if pinned or ring_kib != 1024:
            continue
        projected, requests = Counter(), Counter()
        for transfer in transfers.values():
            family = matrix_family(transfer["weight"])
            projected[family] += transfer["size"]
            requests[family] += 1
        assert projected["tied"] == head and projected.total() == mem["projection_bytes"]
        assert projected.total() + info["lookup_pi_bytes"] == row["pi_bytes"]
        result["cart"], crossings = cart_layout(mem, shape, transfers)
        result.update(streamed=row, matrix_bytes=dict(projected), matrix_reads=dict(requests),
                      embedding_read_bytes=lookups,
                      lexical_read_bytes=info["lookup_pi_bytes"] - lookups)
        # Only the live attention lengths change. Keep the 128-token cache,
        # full lexical lookup, physical readout and identical staging leases.
        # A length of 128 prices the endpoint even when no more reply IDs fit.
        samples = {}
        for live in (16, 32, 64, 96):
            shorter = graph("S1", live, dense=shape)
            jobs, short_info = program(shorter, mem, staging_bytes=ring_kib << 10)
            assert short_info["rdram_bytes"] == ram and short_info["pi_bytes"] == row["pi_bytes"]
            samples[live] = _metrics(schedule_tasks(jobs, CAPACITIES))["ms"]
        result["live_ms"] = {**samples, CONTEXT: row["ms"]}

        # Replay the same dependency graph with slower service. Do not add
        # PI and RSP durations, since they overlap under the same ring leases.
        def stress(resources=frozenset(), updates=None):
            updates = updates or {}
            delayed = []
            for task in tasks:
                ticks = updates.get(task.name, task.ticks)
                if resources.intersection(task.resources):
                    ticks = ceil(ticks * 1.25)
                delayed.append(replace(task, ticks=ticks))
            return schedule_tasks(delayed, CAPACITIES).makespan_ticks * MS

        # The measured 768-input band motivates a sensitivity for these
        # 512-input bands, not a hardware calibration. Preserve setup separately.
        slow_head = {name.removesuffix(".pi") + ".rsp": ceil(128 * WIDTH * TICK_HZ / 33e6)
                     for name, tr in transfers.items() if tr["weight"] == "vocab"}
        extra_setup = ceil(PI_SETUP_US * TICK_HZ / 1e6)
        split = {task.name: task.ticks + extra_setup for task in tasks if task.name in crossings}
        assert len(slow_head) == requests["tied"] and slow_head.keys() <= {t.name for t in tasks}
        result["stress_ms"] = {"pi80": stress({"pi"}), "rsp80": stress({"rsp"}),
                               "both80": stress({"pi", "rsp"}), "head33": stress(updates=slow_head),
                               "manual_matrix_page_setup": stress(updates=split)}
    result["placements"] = placements
    return result


def study():
    cases = {name: layout(shape) for name, shape in {**RECIPES, **PROPOSALS}.items()}
    return dict(evidence="SIM-UNVALIDATED", context=CONTEXT, assigned_ids=ASSIGNED,
                proposals=list(PROPOSALS), cases=cases,
                rates=dict(pi_mb_s=PI_MB_S, setup_us=PI_SETUP_US, ticks_s=TICK_HZ,
                           w4_mmac_s=W4_MMAC_S, w8_mmac_s=W8_MMAC_S),
                limits=dict(held=HELD, split=SPLIT, strict_ram=STRICT, extra_surface=SURFACE))


if __name__ == "__main__":
    print(json.dumps(study(), indent=2))
