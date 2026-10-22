"""CLI for self-replay; deliberately rejects uncalibrated policy prediction."""
import argparse
import json
from pathlib import Path

from .engine import replay_recorded
from .trace import TICKS_HZ, load_trace


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", nargs="+", type=Path, help="x5v6 event CSV(s)")
    parser.add_argument("--perfetto-dir", type=Path,
                        help="optional self-replay Perfetto JSONs (never predictions)")
    args = parser.parse_args(argv)
    from .resource_replay import replay_resources
    for path in args.trace:
        graph = load_trace(path)
        replay = replay_recorded(graph)
        resources = replay_resources(graph)
        overlay = None
        if args.perfetto_dir:
            from .perfetto_overlay import export_trace_overlay
            overlay = args.perfetto_dir / (path.parent.parent.name + "_" + path.stem + ".json")
            export_trace_overlay(graph, resources, overlay)
        print(json.dumps({
            "label": "SIM self-replay, physical-trace-anchored, NOT predictive",
            "capture": str(path),
            "operations": len(graph.operations),
            "steady_ticks": replay.steady_ticks,
            "steady_ms": replay.steady_ticks * 1000 / TICKS_HZ,
            "token_walls_ticks": replay.token_walls,
            "resource_busy_ticks": replay.resource_busy_ticks,
            "waits_ticks": replay.waits_ticks,
            "invariant_ok": replay.invariant_ok,
            "resource_replay_intervals": resources.matched_intervals,
            "cpu_isr_wall_error_ticks": resources.modeled_main_wall_ticks - resources.main_wall_ticks,
            "perfetto_json": str(overlay) if overlay else None,
            "ambiguities": graph.ambiguities,
        }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
