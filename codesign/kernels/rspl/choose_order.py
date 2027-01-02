"""Choose an RSP image only after comparing its output to integer fixtures.

The fixture module supplies the launch ABI, unrolling, and expected words.
The selector is independent of the operation, data format, and model.
"""
import argparse
from dataclasses import dataclass
from importlib import import_module
import json
from pathlib import Path
import sys
from typing import Callable

from tooling import HERE, assemble, compile_rs, event_run, normalize, preflight, run


def straight_order(listing):
    """Schedule each basic block of the unreordered compiler output."""
    sys.path.insert(0, str(HERE.parent / "generate"))
    import straight

    lines = list(normalize(listing))
    report = {}
    for name, block in straight.blocks("\n".join(lines)):
        old = [line for _, line in block]
        new, info = straight.solve(old, tries=4, time_limit_s=1, issue_cost=straight.ares_cycles)
        report[f"{name}:{block[0][0] + 1}"] = {**info, "as_written_issue": straight.ares_cycles(old)}
        for (index, _), line in zip(block, new):
            lines[index] = "    " + line
    return "\n".join(lines), report


@dataclass
class Comparison:
    link: Callable[[str, str], str]
    fixtures: Callable[[bytes], list[event_run.Program]]
    timing_case: str
    schedule: Callable[[str], tuple[str, object]] = straight_order
    unroll: Callable[[Path, Path], Path] = lambda source, _: source


def choose(source, comparison, out):
    out.mkdir(parents=True, exist_ok=True)
    wide = comparison.unroll(source, out)
    if wide != source:
        preflight(wide)
    plain = compile_rs(source, "as-written", folder=out)
    unrolled = plain if wide == source else compile_rs(wide, "unrolled-as-written", folder=out)
    native = compile_rs(source, "rspl-order", reorder=True, folder=out)
    wide_native = native if wide == source else compile_rs(wide, "unrolled-order", reorder=True, folder=out)
    solved, schedule = comparison.schedule(unrolled)
    variants = {"as-written": plain, "rspl-order": native, "unrolled-order": wide_native, "cp-sat": solved}
    rows, images = {}, {}
    for name, listing in variants.items():
        linked = comparison.link(listing, name)
        (out / f"{name}-linked.S").write_text(linked)
        try:
            code = assemble(linked)
        except RuntimeError as error:
            rows[name] = {"rejected": str(error)}
            continue
        (out / f"{name}.bin").write_bytes(code)
        images[name] = code
        rows[name] = row = {"imem_bytes": len(code), "size_source": "assembled .text length"}
        if name == "cp-sat":
            row["schedule"] = schedule
        if len(code) > 4096:
            row["rejected"] = "assembled image exceeds RSP IMEM"
            continue
        fixtures = comparison.fixtures(code)
        if not fixtures or any(not p.outputs or not all(data for _, _, data in p.outputs) for p in fixtures):
            raise ValueError("every fixture must have nonempty expected output bytes")
        try:
            results = run(fixtures)
        except RuntimeError as error:
            row["rejected"] = str(error)
            continue
        timing = results[comparison.timing_case]
        if any(results[p.name]["words"] != sum(len(data) // 4 for _, _, data in p.outputs) for p in fixtures):
            row["rejected"] = "emulator did not check all expected words"
            continue
        row.update(cycles=round(timing["us"] * 62.5), us=timing["us"], rules=timing["rules"], bus="idle",
                   timing_source="event emulator, launch to halt", timing_case=comparison.timing_case,
                   output_words_exact=sum(item["words"] for item in results.values()),
                   cases={case: {"cycles": round(item["us"] * 62.5), "words": item["words"]}
                          for case, item in results.items()})
    exact = [name for name, row in rows.items() if "cycles" in row]
    winner = min(exact, key=lambda name: (rows[name]["cycles"], rows[name]["imem_bytes"])) if exact else None
    report = {"source": str(source), "winner": winner, "variants": rows}
    (out / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    if winner is None:
        raise RuntimeError("no candidate passed the emulator word checks")
    (out / "best.bin").write_bytes(images[winner])
    (out / "best.S").write_text(comparison.link(variants[winner], winner))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--fixture", required=True, help="Python module with comparison(settings)")
    parser.add_argument("--settings", default="{}", help="JSON passed to the fixture factory")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        comparison = import_module(args.fixture).comparison(json.loads(args.settings))
        report = choose(args.source, comparison, args.output)
    except (ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
