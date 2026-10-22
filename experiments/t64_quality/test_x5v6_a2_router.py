"""A2 512xE FP32 router safety tests. Host-only: no physical timing claims."""
from __future__ import annotations
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

def test_a2_router_init_and_fail_closed(tmp_path: Path) -> None:
    src = tmp_path / "router.c"
    src.write_text(r'''
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include "x5v6_moe.h"
float x5v6_router_weight[2 * X5V6_G][X5V6_MOE_E][512];
int x5v6_router_initialized;
int32_t x5v6_router_margin_units[2 * X5V6_G];
int main(void) {
    float x[512] = {0};
    uint8_t routes[11] = {0};
    x[0] = 1;
    if (x5v6_moe_routes(x, 10, 10, routes)) return 1;
    x5v6_router_init();
    if (!x5v6_moe_routes(x, 10, 10, routes)) return 2;
    for (int i=0;i<10;i++) if(routes[i]>=10) return 3;
    if (x5v6_moe_routes(x, 11, 10, routes)) return 4;
    if (x5v6_moe_routes(x, 10, 11, routes)) return 5;
    if (x5v6_moe_routes(x, 10, 0, routes)) return 6;
    puts("A2 FP32 routing fail-closed PASS");
    return 0;
}
''')
    exe = tmp_path / "router"
    subprocess.run(["cc", "-O2", "-ffp-contract=off", "-std=c11",
        "-DX5V6_G=5", "-DX5V6_A2=1", "-DX5V6_MOE_E=10", "-DX5V6_MOE_ROUTER_GEMV=1",
        "-I" + str(ROOT / "benchmarks/n64/heldout_x5_v6"), str(src),
        "-lm", "-o", str(exe)], check=True)
    result = subprocess.run([str(exe)], check=True, text=True,
                            capture_output=True)
    assert "PASS" in result.stdout


def test_a2_router_bit_exact_across_compiler_settings(tmp_path: Path) -> None:
    """Same A2 router: -O0 vs -O2, optionally -ffloat-store; output bytes match."""
    src = tmp_path / "router_variants.c"
    src.write_text(r'''
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "x5v6_moe.h"
float x5v6_router_weight[2 * X5V6_G][X5V6_MOE_E][512];
int x5v6_router_initialized;
int32_t x5v6_router_margin_units[2 * X5V6_G];
int main(void) {
    float x[512];
    uint8_t route[2 * X5V6_G];
    x5v6_router_init();
    uint32_t seed=0x2a3ee53au;
    for (unsigned testcase=0; testcase<96; ++testcase) {
        for (unsigned d=0; d<512; ++d) {
            seed = seed*1664525u+1013904223u;
            int v=(int)((seed >> 8) % 199u)-99;
            /* Include quantization boundaries with tiny opposite perturbations
             * and large inputs, exercising deterministic saturation. */
            float delta = (testcase&1u) ? 0x1p-20f : -0x1p-20f;
            x[d] = (float)v / 32.0f + delta;
        }
        if (!x5v6_moe_routes(x,2*X5V6_G,X5V6_MOE_E,route)) return 2;
        for (unsigned layer=0; layer<2*X5V6_G; ++layer) {
            printf("%u:%u:%ld\n",testcase,(unsigned)route[layer],
                   (long)x5v6_router_margin_units[layer]);
        }
    }
    return 0;
}
''')
    outputs = {}
    variants = [
        ("O0", ["-O0"]),
        ("O2", ["-O2"]),
        ("O2_floatstore", ["-O2", "-ffloat-store"]),
    ]
    for name, flags in variants:
        exe = tmp_path / name
        cmd = ["cc", "-std=c11", "-fno-fast-math", "-ffp-contract=off",
               "-DX5V6_A2=1", "-DX5V6_G=5", "-DX5V6_MOE_E=10",
               "-DX5V6_MOE_ROUTER_GEMV=1",
               "-I" + str(ROOT / "benchmarks/n64/heldout_x5_v6"),
               str(src), "-lm", "-o", str(exe), *flags]
        cp = subprocess.run(cmd, capture_output=True, text=True)
        if cp.returncode != 0 and name == "O2_floatstore":
            # Clang toolchains without -ffloat-store are common on macOS.
            continue
        assert cp.returncode == 0, cp.stderr
        outputs[name] = subprocess.run([str(exe)], check=True,
                                       capture_output=True).stdout
        assert len(outputs[name].splitlines()) == 960
    assert outputs["O0"] == outputs["O2"]
    if "O2_floatstore" in outputs:
        assert outputs["O2"] == outputs["O2_floatstore"]
