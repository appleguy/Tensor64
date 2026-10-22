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
