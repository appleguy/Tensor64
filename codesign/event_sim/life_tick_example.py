"""LifeTick example for generic Tick resource-DAG scheduler.

A *synthetic*, explicitly uncalibrated two-stage tile pipeline.
It tests what deterministic work/dependency modeling makes possible,
not how fast the N64 actually is. No token-specific Tick hooks change.

  python -m codesign.event_sim.life_tick_example --tiles 16 --out /Volumes/NVM/AI_Agent_Runtime/tmp/<lane>/life-tick-demo
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .resource_dag_cli import evaluate_spec


def build_life_tasks(
        tiles: int,
        pack: int,
        dma_in: int,
        rsp: int,
        dma_out: int,
        scatter: int,
        *, overlap: bool = True) -> list[dict]:
    """One RSPQ command in flight, two CPU staging buffers.

    A CPU pack of tile N+1 may overlap the previous RSP computation,
    but each 64x8 DMA packet is immutable from submission until scatter.
    The RSP command N+1 cannot be submitted until tile N is scattered.
    This is conservative; it does not invent speculative SP DMA overlap.
    """
    for name, value in dict(tiles=tiles, pack=pack, dma_in=dma_in,
            rsp=rsp, dma_out=dma_out, scatter=scatter).items():
        if type(value) is not int or value < (1 if name == "tiles" else 0):
            raise ValueError(f"{name} invalid")
    tasks: list[dict] = []

    def add(name: str, duration: int, resources: list[str],
            deps: list[str]) -> None:
        tasks.append(dict(name=name, ticks=duration,
                          resources=resources, depends_on=deps))
    for tile in range(tiles):
        prior = f"scatter:{tile-1}"
        pack_deps: list[str] = []
        if tile:
            pack_deps.append(f"pack:{tile-1}")
        if overlap:
            if tile >= 2:
                pack_deps.append(f"scatter:{tile-2}")
        elif tile:
            pack_deps.append(prior)
        add(f"pack:{tile}", pack, ["cpu"], pack_deps)

        # Single outstanding RSPQ task: explicit join before next issue.
        start_deps = [f"pack:{tile}"]
        if tile:
            start_deps.append(prior)
        add(f"dma_in:{tile}", dma_in, ["sp_dma", "rdram"], start_deps)
        add(f"rsp:{tile}", rsp, ["rsp"], [f"dma_in:{tile}"])
        add(f"dma_out:{tile}", dma_out, ["sp_dma", "rdram"],
            [f"rsp:{tile}"])
        add(f"scatter:{tile}", scatter, ["cpu"], [f"dma_out:{tile}"])
    return tasks


def example_spec(tiles: int = 16, *, overlap: bool = True) -> dict:
    """Durations intentionally synthetic, not fitted to N64 captures."""
    return {
        "schema": "tick.resource-dag.v1",
        "name": ("Life CPU/SP-DMA/RSP tiled pipeline "
                 + ("overlap" if overlap else "serial")),
        "evidence": "SIM-UNVALIDATED",
        "ticks_per_second": 46_875_000,
        "capacities": {
            "cpu": 1, "rsp": 1, "sp_dma": 1, "rdram": 1,
        },
        "tasks": build_life_tasks(
            tiles=tiles, pack=8, dma_in=4, rsp=20,
            dma_out=4, scatter=6, overlap=overlap,
        ),
        "assumptions": [
            "Synthetic sample only. Actual CPU pack/SP DMA/RSP/CPU scatter "
            "times have NOT been independently calibrated.",
            "RSPQ permits only one outstanding tile task; all DMA in/out "
            "phases serialize on the single SP DMA engine.",
            "Resource 'rdram' means only modeled exclusive DMA phases. "
            "VI contention and memory-system arbitration are UNKNOWN.",
            "CPU source prepares tile N+1 while RSP computes tile N. "
            "Two tile buffers are reused only after prior scatters.",
        ],
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tiles", type=int, default=16)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        p.error("--out must be empty")
    args.out.mkdir(parents=True, exist_ok=True)
    result = {}
    for mode, overlap in (("serial", False), ("overlap", True)):
        spec = example_spec(args.tiles, overlap=overlap)
        schedule, trace = evaluate_spec(spec)
        (args.out / f"{mode}_schedule.json").write_text(
            json.dumps(schedule, indent=2) + "\n")
        (args.out / f"{mode}_trace.json").write_text(
            json.dumps(trace, indent=2) + "\n")
        result[mode] = schedule["makespan_ticks"]
    print(json.dumps({"provenance": "SIM-UNVALIDATED",
                      "synthetic_makespan_ticks": result,
                      "synthetic_overlap_gain_pct":
                      (1-result["overlap"]/result["serial"])*100},
                     indent=2))


if __name__ == "__main__":
    main()
