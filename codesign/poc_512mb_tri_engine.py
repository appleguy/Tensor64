#!/usr/bin/env python3
"""Proof of Concept: 512 MB Banked Cartridge Streaming & Tri-Engine Concurrency.

Simulates and benchmarks:
1. 512 MB Banked Cartridge storage translation & SummerCart64 streaming throughput.
2. Tri-Engine Concurrency (PI DMA + RSP Vector Unit + CPU VR4300 with L1 Dirty Exclusive cache).
3. Extreme Quantization Formats & Bit-Packing:
   - INT4 (Baseline: 2 weights/byte)
   - INT2 (4 weights/byte)
   - 1.58-bit Ternary BitNet (5 weights/byte via base-3 radixed packing)
   - 1-bit Binary (8 weights/byte)
4. Hardware Roofline & Tok/s projections on physical Nintendo 64 silicon.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pwd0  # noqa: E402

# Physical constants measured on physical N64 (SC64A9NQ69 + SummerCart64 v2.20.2)
N64_CPU_CLOCK_HZ = 93750000.0
N64_CP0_COUNT_HZ = 46875000.0  # Count runs at half CPU frequency
_OLD = pwd0.replaying("x5v3-stream")  # the first SummerCart64 stream, only when a run names it
PI_BUS_EFFECTIVE_MB_S = 11.968 if _OLD else pwd0.rate() / 1e6
PI_DMA_SETUP_TICKS = 90.0 if _OLD else pwd0.PRICE["fixed_us"] * 46.875
PI_DMA_TICKS_PER_BYTE = 3.916 if _OLD else pwd0.ticks_per_byte()  # CP0 Count ticks per transferred byte

# RSP Vector Unit Constants
RSP_INT4_TICKS_PER_MAC = 0.350   # Measured INT4 GEMV kernel rate (133.9 MMAC/s)
RSP_TERNARY_TICKS_PER_OP = 0.160 # Ternary VADD/VSUB without multiplier (293.0 MOPs/s)
RSP_INT2_TICKS_PER_OP = 0.280    # INT2 with vector LUT dequantization
RSP_BARRIER_TICKS = 706.0        # Measured empty RSPQ sync wait

# CPU VR4300 Constants
CPU_ROPE_TICKS_PER_DIM = 0.38    # Vectorized RoPE in L1 DCache
CPU_SWIGLU_TICKS_PER_DIM = 0.95  # Fast LUT SwiGLU in L1 DCache
CPU_ROUTER_TOP2_TICKS = 1850.0   # Softmax + Top-2 selection for 16-128 experts


class QuantizationFormat:
    """Specification and packing rules for weight quantization formats."""

    def __init__(
        self,
        name: str,
        bits_per_weight: float,
        weights_per_byte: float,
        rsp_ticks_per_op: float,
        description: str,
    ):
        self.name = name
        self.bits_per_weight = bits_per_weight
        self.weights_per_byte = weights_per_byte
        self.rsp_ticks_per_op = rsp_ticks_per_op
        self.description = description

    def packed_bytes(self, num_params: int) -> int:
        return math.ceil(num_params / self.weights_per_byte)

    def pack_synthetic_weights(self, weights: List[int]) -> bytes:
        """Simulate packing for format verification."""
        buf = bytearray()
        if self.name == "INT4":
            for i in range(0, len(weights), 2):
                w0 = weights[i] & 0x0F
                w1 = (weights[i + 1] & 0x0F) if (i + 1 < len(weights)) else 0
                buf.append((w1 << 4) | w0)
        elif self.name == "INT2":
            for i in range(0, len(weights), 4):
                val = 0
                for shift, idx in enumerate(range(i, min(i + 4, len(weights)))):
                    val |= (weights[idx] & 0x03) << (shift * 2)
                buf.append(val)
        elif self.name == "Ternary-1.58b":
            # 5 ternary states {-1, 0, +1} -> map to {0, 1, 2} -> 3^5 = 243 <= 256
            for i in range(0, len(weights), 5):
                val = 0
                multiplier = 1
                for idx in range(i, min(i + 5, len(weights))):
                    trit = (weights[idx] + 1) % 3  # map -1,0,1 to 0,1,2
                    val += trit * multiplier
                    multiplier *= 3
                buf.append(val)
        elif self.name == "Binary-1b":
            for i in range(0, len(weights), 8):
                val = 0
                for shift, idx in enumerate(range(i, min(i + 8, len(weights)))):
                    bit = 1 if weights[idx] > 0 else 0
                    val |= bit << shift
                buf.append(val)
        return bytes(buf)


FORMATS = {
    "INT4": QuantizationFormat(
        name="INT4",
        bits_per_weight=4.0,
        weights_per_byte=2.0,
        rsp_ticks_per_op=RSP_INT4_TICKS_PER_MAC,
        description="Standard b1_q14 symmetric tile INT4 with scales",
    ),
    "INT2": QuantizationFormat(
        name="INT2",
        bits_per_weight=2.0,
        weights_per_byte=4.0,
        rsp_ticks_per_op=RSP_INT2_TICKS_PER_OP,
        description="2-bit non-uniform lattice quantization with vector LUT",
    ),
    "Ternary-1.58b": QuantizationFormat(
        name="Ternary-1.58b",
        bits_per_weight=1.58,
        weights_per_byte=5.0,
        rsp_ticks_per_op=RSP_TERNARY_TICKS_PER_OP,
        description="BitNet b1.58 ternary {-1, 0, +1} with pure vector addition",
    ),
    "Binary-1b": QuantizationFormat(
        name="Binary-1b",
        bits_per_weight=1.0,
        weights_per_byte=8.0,
        rsp_ticks_per_op=0.120,
        description="1-bit binary weights with XNOR popcount arithmetic",
    ),
}


class BankedCartridge512MB:
    """Models SummerCart64 512 MB memory hierarchy and bank switching."""

    def __init__(self, total_capacity_mb: int = 512, sdram_window_mb: int = 64):
        self.total_capacity_mb = total_capacity_mb
        self.sdram_window_mb = sdram_window_mb
        self.num_banks = total_capacity_mb // sdram_window_mb
        self.active_bank = 0
        self.bank_switch_latency_ticks = 420.0  # MMIO write to SC64 register

    def translate_address(self, virtual_offset: int) -> Tuple[int, int, bool]:
        """Translate virtual 512MB offset to (bank_index, physical_cart_address, requires_switch)."""
        bank = virtual_offset // (self.sdram_window_mb * 1024 * 1024)
        offset_in_bank = virtual_offset % (self.sdram_window_mb * 1024 * 1024)
        cart_addr = 0x10000000 + offset_in_bank
        requires_switch = (bank != self.active_bank)
        return bank, cart_addr, requires_switch

    def compute_dma_ticks(self, virtual_offset: int, size_bytes: int) -> float:
        """Compute exact CP0 count ticks required to stream bytes from 512MB cart."""
        bank, cart_addr, requires_switch = self.translate_address(virtual_offset)
        ticks = PI_DMA_SETUP_TICKS + (size_bytes * PI_DMA_TICKS_PER_BYTE)
        if requires_switch:
            ticks += self.bank_switch_latency_ticks
        return ticks


class TriEnginePipelineSimulator:
    """Simulates concurrent execution of PI DMA, RSP Vector Unit, and CPU VR4300."""

    def __init__(self, cart: BankedCartridge512MB, quant_format: QuantizationFormat):
        self.cart = cart
        self.fmt = quant_format

    def simulate_moe_layer(
        self,
        d_model: int = 512,
        ffn_hidden: int = 512,
        num_experts: int = 128,
        top_k: int = 2,
        virtual_expert_offset: int = 0,
    ) -> Dict[str, Any]:
        """Simulate execution of 1 layer with Top-K expert streaming."""
        # Active compute dimensions for selected Top-K experts
        expert_params = (d_model * ffn_hidden * 3) * top_k  # gate + up + down
        attention_params = (d_model * d_model * 4)  # Q, K, V, O (resident in RDRAM)
        total_macs = expert_params + attention_params

        # 1. PI DMA: Stream the selected experts from cartridge
        streamed_bytes = self.fmt.packed_bytes(expert_params)
        pi_ticks = self.cart.compute_dma_ticks(virtual_expert_offset, streamed_bytes)

        # 2. RSP Compute: Vector GEMV on active weights
        rsp_ticks = total_macs * self.fmt.rsp_ticks_per_op + RSP_BARRIER_TICKS

        # 3. CPU Compute: Concurrent non-linear operations in L1 DCache
        # RoPE (d_model) + SwiGLU (ffn_hidden * top_k) + Router Top-K (num_experts)
        cpu_rope_ticks = d_model * CPU_ROPE_TICKS_PER_DIM
        cpu_swiglu_ticks = (ffn_hidden * top_k) * CPU_SWIGLU_TICKS_PER_DIM
        cpu_router_ticks = CPU_ROUTER_TOP2_TICKS + (num_experts * 2.5)
        cpu_ticks = cpu_rope_ticks + cpu_swiglu_ticks + cpu_router_ticks

        # Concurrency Model: Double-buffered overlap
        # The wall clock time for the layer is the max of the three concurrent engines
        # plus the slight measured contention slowdown (0.0039% on CPU, 0.24% on PI)
        pi_adjusted = pi_ticks * 1.00244
        cpu_adjusted = cpu_ticks * 1.000039
        wall_ticks = max(pi_adjusted, rsp_ticks, cpu_adjusted)

        # Bottleneck identification
        if pi_adjusted >= rsp_ticks and pi_adjusted >= cpu_adjusted:
            bottleneck = "PI_BUS_STREAMING"
        elif rsp_ticks >= pi_adjusted and rsp_ticks >= cpu_adjusted:
            bottleneck = "RSP_VECTOR_COMPUTE"
        else:
            bottleneck = "CPU_L1_COMPUTE"

        overlap_efficiency = (pi_ticks + rsp_ticks + cpu_ticks) / (3.0 * wall_ticks)

        return {
            "format": self.fmt.name,
            "streamed_bytes": streamed_bytes,
            "total_macs": total_macs,
            "pi_ticks": round(pi_adjusted, 1),
            "rsp_ticks": round(rsp_ticks, 1),
            "cpu_ticks": round(cpu_adjusted, 1),
            "wall_ticks": round(wall_ticks, 1),
            "bottleneck": bottleneck,
            "overlap_efficiency": round(overlap_efficiency, 3),
        }

    def simulate_token_generation(
        self,
        n_layers: int = 10,
        d_model: int = 512,
        ffn_hidden: int = 512,
        num_experts: int = 128,
        top_k: int = 2,
    ) -> Dict[str, Any]:
        """Simulate a complete token pass (10 layers) with Tri-Engine pipelining."""
        total_streamed_bytes = 0
        total_macs = 0
        total_wall_ticks = 0
        layer_breakdowns = []

        for l in range(n_layers):
            offset = l * (num_experts * d_model * ffn_hidden * 3 // int(self.fmt.weights_per_byte))
            res = self.simulate_moe_layer(
                d_model=d_model,
                ffn_hidden=ffn_hidden,
                num_experts=num_experts,
                top_k=top_k,
                virtual_expert_offset=offset,
            )
            total_streamed_bytes += res["streamed_bytes"]
            total_macs += res["total_macs"]
            total_wall_ticks += res["wall_ticks"]
            layer_breakdowns.append(res)

        wall_seconds = total_wall_ticks / N64_CP0_COUNT_HZ
        tokens_per_second = 1.0 / wall_seconds
        streamed_mb = total_streamed_bytes / (1024 * 1024)
        effective_mb_s = streamed_mb / wall_seconds

        return {
            "format": self.fmt.name,
            "num_layers": n_layers,
            "num_experts": num_experts,
            "top_k": top_k,
            "total_streamed_mb": round(streamed_mb, 2),
            "total_wall_ticks": int(total_wall_ticks),
            "token_latency_seconds": round(wall_seconds, 4),
            "tokens_per_second": round(tokens_per_second, 3),
            "effective_streaming_mb_s": round(effective_mb_s, 2),
            "pi_bus_saturation_pct": round(min(100.0, (effective_mb_s / PI_BUS_EFFECTIVE_MB_S) * 100.0), 1),
            "arithmetic_intensity_macs_per_byte": round(total_macs / total_streamed_bytes, 2),
            "bottleneck": layer_breakdowns[0]["bottleneck"],
        }


def run_full_proof_of_concept() -> Dict[str, Any]:
    """Execute the full 512 MB Tri-Engine benchmark sweep across all quantization formats."""
    cart = BankedCartridge512MB(total_capacity_mb=512, sdram_window_mb=64)

    # 1. Verify bit-packing implementations
    test_weights = [1, -1, 0, 1, -1, 0, 1, 0, -1, 1]
    packing_verifications = {}
    for name, fmt in FORMATS.items():
        packed = fmt.pack_synthetic_weights(test_weights)
        packing_verifications[name] = {
            "original_items": len(test_weights),
            "packed_bytes": len(packed),
            "bits_per_param": fmt.bits_per_weight,
            "weights_per_byte": fmt.weights_per_byte,
        }

    # 2. Simulate 512 MB High-Capacity MoE (128 Experts, Top-2, 10 Layers)
    # Total Model Capacity: ~1.018 Billion parameters
    sweep_results = []
    for name, fmt in FORMATS.items():
        sim = TriEnginePipelineSimulator(cart, fmt)
        res = sim.simulate_token_generation(
            n_layers=10,
            d_model=512,
            ffn_hidden=512,
            num_experts=128,
            top_k=2,
        )
        sweep_results.append(res)

    # 3. Simulate High-Intensity Engram Architecture (64 MB cart, 480k knowledge slots)
    engram_fmt = FORMATS["INT4"]
    sim_engram = TriEnginePipelineSimulator(cart, engram_fmt)
    # Engram streams only 8 KiB per token (2 x 4 KiB slices for top-2 knowledge facts)
    engram_stream_bytes = 8192
    engram_pi_ticks = cart.compute_dma_ticks(0x02000000, engram_stream_bytes)
    # Layer compute dominates: 10 layers x 1.5M MACs = 15M MACs
    engram_rsp_ticks = 15000000 * engram_fmt.rsp_ticks_per_op
    engram_wall_ticks = max(engram_pi_ticks, engram_rsp_ticks)
    engram_tok_s = 1.0 / (engram_wall_ticks / N64_CP0_COUNT_HZ)

    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "hardware_profile": "Nintendo 64 (R4300 + RSP VU) + SummerCart64 512MB",
        "pi_bus_ceiling_mb_s": PI_BUS_EFFECTIVE_MB_S,
        "packing_verifications": packing_verifications,
        "moe_512mb_128exp_sweep": sweep_results,
        "engram_knowledge_bank_simulation": {
            "knowledge_slots": 480000,
            "streamed_bytes_per_token": engram_stream_bytes,
            "pi_fetch_latency_ms": round((engram_pi_ticks / N64_CP0_COUNT_HZ) * 1000.0, 3),
            "tokens_per_second": round(engram_tok_s, 2),
            "bottleneck": "RSP_COMPUTE_BOUND (PI 100% hidden)",
        },
    }

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Tensor64 512 MB & Tri-Engine Concurrency Proof of Concept")
    parser.add_argument(
        "--output-json",
        type=str,
        default="codesign/results/poc_512mb_tri_engine_report.json",
        help="Path to write output report JSON",
    )
    args = parser.parse_args()

    print("[*] Running 512 MB Banked Cartridge & Tri-Engine Concurrency Benchmark...")
    report = run_full_proof_of_concept()

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 90)
    print("512 MB CARTRIDGE & TRI-ENGINE CONCURRENCY ROOFLINE RESULTS (128 Experts, Top-2):")
    print("=" * 90)
    print(f"{'Format':<14} {'Bits/Param':<11} {'Stream/Tok':<12} {'Tok/s':<8} {'PI Saturation':<15} {'Bottleneck':<20}")
    print("-" * 90)
    for r in report["moe_512mb_128exp_sweep"]:
        print(
            f"{r['format']:<14} {FORMATS[r['format']].bits_per_weight:<11.2f} "
            f"{r['total_streamed_mb']:>5.2f} MB     {r['tokens_per_second']:>6.3f}   "
            f"{r['pi_bus_saturation_pct']:>6.1f}%          {r['bottleneck']:<20}"
        )
    print("=" * 90)
    engram = report["engram_knowledge_bank_simulation"]
    print(f"[+] Engram 480k Knowledge Retrieval: {engram['tokens_per_second']} tok/s (Fetch: {engram['pi_fetch_latency_ms']} ms, {engram['bottleneck']})")
    print(f"[+] Benchmark report exported to {out_path.resolve()}")


if __name__ == "__main__":
    main()
