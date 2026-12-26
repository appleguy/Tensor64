"""Schedule one warm decode token for the pinned EmotionMachine PyraLM-50M.

Run as python -m codesign.event_sim.pyralm_tick --scenario cart --context 128.
This adapter prices an implementation plan with transferred measurements and
explicit proxies. It neither loads the checkpoint nor executes its arithmetic.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from math import ceil, isfinite
from pathlib import Path

from .resource_dag import Task, chrome_trace, schedule_tasks

REVISION = "c782811db316b94366e667b39425e92dcd7fbc5c"
FFN = (1376,) * 5 + (992,) * 5 + (752,) * 3 + (736,) * 2 + (544,) * 5
WIDTH, Q_HEADS, KV_HEADS, HEAD_DIM = 512, 8, 2, 64
WINDOW, VOCAB, HEAD_ROWS = 16, 16384, 128
TILE_BYTES = 1032
W8_BLOCK = HEAD_ROWS * (WIDTH + 4)
TICK_HZ = 46_875_000
MIB = 1 << 20
DMA_LIMIT = 64 << 10
SD_BUFFER = 128 << 10
SCENARIOS = ("cart", "pinned", "sd-serial", "sd-overlap")
RDRAM_BYTES = 8 * MIB
PIN_GUARD = 256 << 10


@dataclass(frozen=True)
class Matrix:
    name: str
    rows: int
    columns: int

    @property
    def tiles(self) -> tuple[int, int]:
        return ceil(self.rows / 32), ceil(self.columns / 64)

    def slabs(self):
        row_tiles, col_tiles = self.tiles
        row_bytes = col_tiles * TILE_BYTES
        batch = DMA_LIMIT // row_bytes
        for first in range(0, row_tiles, batch):
            tiles = min(batch, row_tiles - first) * col_tiles
            yield tiles * TILE_BYTES, tiles * 32 * 64


def matrices(layer: int) -> tuple[Matrix, ...]:
    ffn = FFN[layer]
    kv = KV_HEADS * HEAD_DIM
    return (
        Matrix("q", WIDTH, WIDTH), Matrix("k", kv, WIDTH), Matrix("v", kv, WIDTH),
        Matrix("o", WIDTH, WIDTH), Matrix("gate", ffn, WIDTH), Matrix("up", ffn, WIDTH),
        Matrix("down", WIDTH, ffn),
    )


def memory(context, pins, cold):
    slots = (len(FFN) - 1) * context + min(WINDOW, context)
    # K and V have independent FP16 scales per head. One shared document/position
    # timeline serves the full histories, with an explicit matching layer-zero ring.
    allocations = {
        "kv_codes_and_scales": slots * 2 * KV_HEADS * (HEAD_DIM + 2),
        "position_and_document_ids": (context + min(WINDOW, context)) * 8,
        "canon_a_c_fp16_history_and_documents": len(FFN) * 2 * 3 * (WIDTH * 2 + 4),
        "v0_current_token_fp32": KV_HEADS * HEAD_DIM * 4,
        "attention_residuals_and_depth_scores": 6 * WIDTH * 4 + 5 * 40 * 4,
        "residual_and_projection_scratch_allowance": 96 << 10,
        "attention_score_and_softmax_scratch": 2 * Q_HEADS * context * 4,
        "learned_small_weights_fp32": 4 * (
            len(FFN) * (2 * 4 * WIDTH + 4 * WIDTH + 2 * HEAD_DIM
                        + Q_HEADS * (WIDTH + 1) + 2 * WIDTH)
            + (len(FFN) - 1) * KV_HEADS + WIDTH
        ),
        "rope_fp32_table": context * HEAD_DIM * 4,
        "fp32_logits": VOCAB * 4,
        "pi_ping_pong": 2 * SD_BUFFER,
        "framebuffers_320x240_rgb16_pair": 2 * 320 * 240 * 2,
        "runtime_tokenizer_stack_allowance": 2 * MIB,
        "pinned_w8": pins * W8_BLOCK,
    }
    return {
        "rdram_bytes": allocations,
        "rdram_assumed_high_water_bytes": sum(allocations.values()),
        "rdram_headroom_bytes": RDRAM_BYTES - sum(allocations.values()),
        "cart_sd_staging_bytes": 2 * SD_BUFFER if cold else 0,
    }


class Decode:
    def __init__(self, scenario, context, position, cold_mib, token, w8_mmac):
        self.scenario = scenario
        self.context = context
        self.visible = position + 1
        self.token = token
        self.w8_mmac = w8_mmac
        self.tasks = []
        self.traffic = Counter()
        self.pi_previous = ()
        self.sd_previous = ()
        self.pi_readers = []
        self.sd_readers = []
        available = memory(context, 0, False)["rdram_headroom_bytes"] - PIN_GUARD
        self.pins = max(0, min(4 * MIB, available)) // W8_BLOCK if scenario == "pinned" else 0
        self.cold_budget = cold_mib * MIB if scenario.startswith("sd-") else 0
        self.cold = self.cold_slabs()

    def cold_slabs(self):
        # Keep the tied table and early layers cart-hot. Page-align each cold
        # slab in the backing file and count SD padding once per refill.
        spans = [(f"L{layer:02d}.{mat.name}.{i}", size)
                 for layer in range(len(FFN)) for mat in matrices(layer)
                 for i, (size, _) in enumerate(mat.slabs())]
        result = {}
        remaining = self.cold_budget
        for name, size in reversed(spans):
            physical = ceil(size / 512) * 512
            if remaining < physical:
                break
            result[name] = physical
            remaining -= physical
        return result

    def add(self, name, us, resources, *deps):
        self.tasks.append(Task(name, ceil(us * TICK_HZ / 1_000_000),
                               resources, tuple(dict.fromkeys(deps))))
        return name

    def cpu(self, name, us, *deps):
        return self.add(name, us, ("cpu",), *deps)

    def read(self, name, size, reader):
        """A PI slot survives through its RSP/CPU reader; the SD slot survives PI."""
        deps = self.pi_previous + tuple(self.pi_readers[-2:-1])
        sd_bytes = self.cold.get(name, 0)
        if sd_bytes:
            if self.scenario == "sd-serial":
                sd_resources = ("sd", "cart")
                # Isolated bulk slope plus a stock fast-mode transition proxy.
                duration = sd_bytes / 22.17 + 204
            else:
                sd_resources = ("sd",)
                duration = sd_bytes / 10.3
            ready = self.add(f"{name}.sd", duration, sd_resources,
                             *self.sd_previous, *self.sd_readers[-2:-1])
            self.sd_previous = (ready,)
            deps += (ready,)
            self.traffic["sd_sector_bytes"] += sd_bytes
            self.traffic["sd_cold_payload_bytes"] += size
        pi_resources = ("pi", "cart") if self.scenario == "sd-serial" else ("pi",)
        fetched = self.add(f"{name}.pi", 1.612 + size / 49.33, pi_resources, *deps)
        self.pi_previous = (fetched,)
        self.pi_readers.append(reader)
        if sd_bytes:
            self.sd_readers.append(fetched)
        self.traffic["pi_bytes"] += size
        return fetched

    def matrix(self, phase, mat, activation):
        done = activation
        for i, (size, macs) in enumerate(mat.slabs()):
            name = f"{phase}.{mat.name}.{i}"
            ready = self.read(name, size, f"{name}.rsp")
            done = self.add(f"{name}.rsp", macs / 120.662, ("rsp",), done, ready)
            self.traffic["w4_tiles"] += size // TILE_BYTES
            self.traffic["w4_bytes"] += size
            self.traffic["w4_padded_macs"] += macs
        # Quantize/reduce at semantic projection boundaries, on the CPU.
        return self.cpu(f"{phase}.{mat.name}.finish", 20 + mat.rows / 24, done)

    def lower(self):
        # The console W8 layout interleaves eight rows, so one token gather is
        # a 4 KiB group plus one aligned word of FP32 scales from the same asset.
        self.traffic["w8_unique_table_bytes"] = VOCAB // HEAD_ROWS * W8_BLOCK
        if self.token // HEAD_ROWS >= self.pins:
            code = self.read("embedding.codes", WIDTH * 8, "embedding.decode")
            scale = self.read("embedding.scale", 8, "embedding.decode")
            predecessors = (code, scale)
        else:
            predecessors = ()
        state = self.cpu("embedding.decode", 90, *predecessors)
        state = self.cpu("depth.commit_embedding", 620, state)
        v0 = None
        for layer in range(len(FFN)):
            phase = f"L{layer:02d}"
            q, k, v, o, gate, up, down = matrices(layer)
            if layer:
                state = self.cpu(f"{phase}.depth.attention", 100, state)
            attn_input = self.cpu(f"{phase}.norm_canon_a", 215, state)
            qkv = self.matrix(phase, q, attn_input)
            qkv = self.matrix(phase, k, qkv)
            qkv = self.matrix(phase, v, qkv)
            attn_deps = (qkv, v0) if v0 else (qkv,)
            append = self.cpu(f"{phase}.qk_norm_rope_value_mix_kv_append", 180, *attn_deps)
            if layer == 0:
                v0 = append
            keys = min(WINDOW, self.visible) if layer == 0 else self.visible
            macs = Q_HEADS * HEAD_DIM * keys
            self.traffic["attention_qk_macs"] += macs
            self.traffic["attention_av_macs"] += macs
            qk = self.add(f"{phase}.attention_qk", macs / 14.804, ("rsp",), append)
            softmax = self.cpu(f"{phase}.masked_softmax", 24 + keys * Q_HEADS / 4, qk)
            av = self.add(f"{phase}.attention_av", macs / 18.102, ("rsp",), softmax)
            gated = self.cpu(f"{phase}.headwise_gate", 975, av, attn_input)
            attn = self.matrix(phase, o, gated)
            partial = self.cpu(f"{phase}.attention_out_norm_depth_mix", 150, attn)
            mlp_input = self.cpu(f"{phase}.norm_canon_c", 215, partial)
            gate_done = self.matrix(phase, gate, mlp_input)
            up_done = self.matrix(phase, up, gate_done)
            act = self.cpu(f"{phase}.swiglu", 30 + FFN[layer] / 8, up_done)
            down_done = self.matrix(phase, down, act)
            state = self.cpu(f"{phase}.mlp_out_norm_partial", 80, down_done)
            if (layer + 1) % 4 == 0 and layer + 1 < len(FFN):
                future_queries = 2 * len(FFN) - (2 * layer + 1)
                state = self.cpu(f"{phase}.depth.commit_block", 40 + future_queries * 15, state)
        state = self.cpu("head.depth_final_norm_quant", 160, state)
        head_end = state
        for band in range(VOCAB // HEAD_ROWS):
            name = f"head.{band:03d}"
            deps = (head_end,)
            if band >= self.pins:
                # Scales are consumed by CPU after RSP writes the row sums.
                deps += (self.read(name, W8_BLOCK, f"{name}.scale"),)
            end = self.add(f"{name}.rsp", HEAD_ROWS * WIDTH / self.w8_mmac, ("rsp",), *deps)
            head_end = self.cpu(f"{name}.scale", 18, end)
            self.traffic["w8_head_bands"] += 1
            self.traffic["w8_head_macs"] += HEAD_ROWS * WIDTH
        self.cpu("sample", 800, head_end)


def evaluate(scenario="cart", context=128, position=None, cold_mib=12,
             token=VOCAB - 1, w8_mmac=65.0):
    position = context - 1 if position is None else position
    if scenario not in SCENARIOS or not 0 <= position < context <= 1024:
        raise ValueError("require a valid scenario and 0 <= position < context <= 1024")
    if not 0 <= token < VOCAB or not 1 <= cold_mib <= 16 or not isfinite(w8_mmac) or w8_mmac <= 0:
        raise ValueError("invalid token, cold MiB, or W8 service rate")
    decode = Decode(scenario, context, position, cold_mib, token, w8_mmac)
    decode.lower()
    capacities = dict.fromkeys(("cpu", "rsp", "pi", "sd", "cart"), 1)
    schedule = schedule_tasks(decode.tasks, capacities)
    transport = [
        Task(task.name, task.ticks if "pi" in task.resources or "sd" in task.resources else 0,
             task.resources, task.depends_on)
        for task in decode.tasks
    ]
    transport_only = schedule_tasks(transport, capacities)
    ms = 1000 / TICK_HZ
    report = {
        "evidence": schedule.evidence,
        "checkpoint_revision": REVISION,
        "scenario": scenario,
        "context_capacity": context,
        "position": position,
        "embedding_token": token,
        "w8_mmac_s_proxy": w8_mmac,
        "cold_target_mib": decode.cold_budget // MIB,
        "traffic": dict(decode.traffic),
        "memory": memory(context, decode.pins, bool(decode.cold)),
        "makespan_ms": schedule.makespan_ticks * ms,
        "transport_only_ms_same_buffers": transport_only.makespan_ticks * ms,
        "incremental_ms_with_compute": (schedule.makespan_ticks - transport_only.makespan_ticks) * ms,
        "busy_ms": {name: schedule.resource_busy_ticks[name] * ms for name in capacities},
        "events": len(decode.tasks),
        "assumptions": [
            "N1 whole-stage W4 and QK/AV service proxies include inner SP DMA. "
            "W8 rate and CPU phases are sensitivities, and concurrent RDRAM/VI cost is unpriced.",
            "Cold slabs are sector-rounded, kept in physical order, and released after PI. "
            "Serial uses isolated large-read slope plus 204 us per refill; overlap uses image-C "
            "aggregate throughput with ordered, double-buffered SDRAM destinations.",
            "Memory allowances include tokenizer, runtime and framebuffers. Permanent head "
            "pins are warm; initial preload, input prefill and first displayed word are outside the schedule.",
        ],
    }
    report["memory"]["cart_matrix_bytes"] = (
        decode.traffic["w8_unique_table_bytes"] + decode.traffic["w4_bytes"]
        - decode.traffic["sd_cold_payload_bytes"]
    )
    return report, schedule


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=SCENARIOS, default="cart")
    parser.add_argument("--context", type=int, default=128)
    parser.add_argument("--position", type=int)
    parser.add_argument("--cold-mib", type=int, default=12)
    parser.add_argument("--token", type=int, default=VOCAB - 1)
    parser.add_argument("--w8-mmac", type=float, default=65.0)
    parser.add_argument("--trace", type=Path, help="write a Chrome/Perfetto trace")
    args = parser.parse_args()
    result, schedule = evaluate(args.scenario, args.context, args.position,
                                args.cold_mib, args.token, args.w8_mmac)
    if args.trace:
        args.trace.write_text(json.dumps(chrome_trace(schedule, TICK_HZ,
                                                     title=f"PyraLM {args.scenario}")) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
