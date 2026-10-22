"""A2 512xE FP32 router safety tests. Host-only: no physical timing claims."""
from __future__ import annotations
import subprocess

import pytest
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


@pytest.mark.parametrize("chunk", [32, 128])
def test_a2_router_defer_chunks_match_one_block(tmp_path: Path, chunk: int) -> None:
    """A2 P3: chunked router (128 = P3, 32 = granularity probe) give the same routes and margins as x5v6_moe_routes(), with chunks interleaved
    in arbitrary bursts (the ROM runs them inside PI fence waits), plus fail-closed begin."""
    src = tmp_path / "router_defer.c"
    src.write_text(r'''
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "x5v6_router_defer.h"
float x5v6_router_weight[2 * X5V6_G][X5V6_MOE_E][512];
int x5v6_router_initialized;
int32_t x5v6_router_margin_units[2 * X5V6_G];
int main(void) {
    float x[512];
    uint8_t ref[2 * X5V6_G];
    static x5v6_router_job j;
    if (x5v6_router_begin(&j, x, 2 * X5V6_G) || j.active) return 10; /* before init */
    x5v6_router_init();
    uint32_t seed = 0x51d3a2b7u;
    unsigned compared = 0;
    for (unsigned testcase = 0; testcase < 96; ++testcase) {
        for (unsigned d = 0; d < 512; ++d) {
            seed = seed * 1664525u + 1013904223u;
            int v = (int)((seed >> 8) % 199u) - 99;
            float delta = (testcase & 1u) ? 0x1p-20f : -0x1p-20f;
            x[d] = (float)v / 32.0f + delta;
        }
        if (!x5v6_moe_routes(x, 2 * X5V6_G, X5V6_MOE_E, ref)) return 2;
        float snap[512]; memcpy(snap, x, sizeof snap);
        if (!x5v6_router_begin(&j, x, 2 * X5V6_G)) return 3;
        for (unsigned d = 0; d < 512; ++d) x[d] = 1e30f; /* the job must use its own snapshot */
        unsigned chunks = 0, layers_seen = 0;
        while (j.active) {
            seed = seed * 1664525u + 1013904223u;
            unsigned burst = 1u + (seed >> 28);
            for (unsigned b = 0; b < burst && j.active; ++b) {
                bool fin = x5v6_router_step(&j); ++chunks;
                if (fin) {
                    unsigned l = j.done - 1u;
                    if (l != layers_seen++) return 4;
                    if (j.routes[l] != ref[l] || j.margin_units[l] != x5v6_router_margin_units[l]) return 5;
                    ++compared;
                }
            }
        }
        if (chunks != X5V6_ROUTER_CHUNKS_PER_TOKEN || j.done != 2 * X5V6_G || x5v6_router_step(&j)) return 6;
        memcpy(x, snap, sizeof snap);
    }
    x[7] = 0.0f / 0.0f;
    if (x5v6_router_begin(&j, x, 2 * X5V6_G) || j.active) return 7;
    x[7] = 0.0f;
    if (x5v6_router_begin(&j, x, 2 * X5V6_G + 1) || j.active) return 8;
    printf("A2 router defer PASS compared=%u\n", compared);
    return 0;
}
''')
    exe = tmp_path / "router_defer"
    subprocess.run(["cc", "-O2", "-std=c11", "-fno-fast-math", "-ffp-contract=off",
                    "-DX5V6_G=5", "-DX5V6_A2=1", "-DX5V6_MOE_E=10", "-DX5V6_MOE_ROUTER_GEMV=1", f"-DX5V6_ROUTER_CHUNK={chunk}u",
                    "-I" + str(ROOT / "benchmarks/n64/heldout_x5_v6"), str(src), "-lm", "-o", str(exe)], check=True)
    out = subprocess.run([str(exe)], check=True, text=True, capture_output=True).stdout
    assert "PASS compared=960" in out


def test_a2_router_defer_builder_strip_is_exact() -> None:
    """Every non-P3 build stages the exact pre-P3 main.c (incl. __LINE__); P3 keeps the blocks."""
    import sys
    sys.path.insert(0, str(ROOT))
    from scripts.build_heldout_x5_v6 import staged_main_bytes, strip_router_defer_optin
    raw = (ROOT / "benchmarks/n64/heldout_x5_v6/x5v6_main.c").read_text()
    stripped = strip_router_defer_optin(raw)
    assert "X5V6_A2_ROUTER_DEFER" not in stripped and "router_" not in stripped.replace("x5v6_router_", "")
    assert b"X5V6_A2_ROUTER_DEFER" not in staged_main_bytes(vi_off=False, a2=True)
    assert b"route_known(" in staged_main_bytes(vi_off=False, a2=True, router_defer=True)
