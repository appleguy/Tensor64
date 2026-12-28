"""Read native Diamond evidence or the mock chip logs. No device access."""
import argparse
import json
from pathlib import Path
import re


def hierarchy(text):
    cells = {}
    for block in text.split("Report for cell ")[1:]:
        name = re.search(r"Instance path:\s+(\S+)", block)[1]
        rows = block.partition("SUB MODULES")[0]
        cells[name] = {k: float(v) for k, v in re.findall(
            r"^ +([A-Z0-9]+)\s+([\d.]+)\s+[\d.]+\s*$", rows, re.M)}
    return cells


def placements(text):
    attempts = []
    for line in text.splitlines():
        p = line.replace("*", " ").split()
        if len(p) != 8 or not re.fullmatch(r"\d+_\d+", p[0]):
            continue
        if p[-1] == "Completed":
            attempts.append(dict(name=p[0], selected="*" in line, unrouted=int(p[1]),
                                 setup_ns=float(p[2]), hold_ns=float(p[4])))
        elif p[-1] == "Skipped":
            attempts.append(dict(name=p[0], skipped=True))
    if sum(p.get("selected", False) for p in attempts) != 1:
        raise ValueError("Expected one selected Diamond result")
    return attempts


def paths(text):
    # TRACE repeats MAXDELAY for hold. Only count the first, setup path.
    pairs = {}
    for block in text.split("Preference: MAXDELAY FROM PORT ")[1:]:
        rule = re.match(r'"(n64_pi_\w+)" TO PORT "(n64_pi_ad\[\d+\])" ([\d.]+) ns', block)
        if not rule or rule[2] in pairs.get(rule[1], {}):
            continue
        path = re.search(r"(Passed|Failed): The following path [^\n]+ by ([\d.]+)ns",
                         block.split("Preference:")[0])
        if not path:
            raise ValueError("MAXDELAY has no timing result")
        sign = 1 if path[1] == "Passed" else -1
        pairs.setdefault(rule[1], {})[rule[2]] = round(float(rule[3]) - sign*float(path[2]), 3)
    return pairs


def route(impl):
    def report(suffix):
        return (impl / ("sc64_impl1" + suffix)).read_text(errors="replace")
    cells = hierarchy(report("_map.hrr"))
    attempts = placements(report(".par"))
    delays = paths(report(".twr"))
    metrics = {"completed": sum("setup_ns" in a for a in attempts),
               "skipped": sum("skipped" in a for a in attempts),
               "passed": sum(a["unrouted"] == 0 and min(a["setup_ns"], a["hold_ns"]) >= 0
                             for a in attempts if "setup_ns" in a)}
    for pin in ("n64_pi_read", "n64_pi_aleh"):
        if len(delays[pin]) != 16:
            raise ValueError(f"incomplete MAXDELAY for {pin}")
        metrics[pin + "_max_ns"] = max(delays[pin].values())
    top = cells["top"]
    metrics.update(logic_lut4=top["LUT4"], ripple_lut4=top["RIPPLE"]*2,
                   ram_lut4=top.get("DISTRAM", 0)*2, pfu_ff=top["PFUREG"], io_ff=top["IOREG"])
    return dict(metrics=metrics, placements=attempts, pi_ns=delays, hierarchy=cells)


def saturation_lost(text, kb):
    word, = re.findall(r"^PASS trace stops when full, status ([0-9a-fA-F]{4})$", text, re.M)
    status = int(word, 16)
    # An enabled, full trace ends just beyond the last halfword. Losing
    # a pending PI event is independent of that storage boundary.
    if kb not in (12, 14) or (status & ~0x4000) != (0xa000 | (kb*512)):
        raise ValueError("wrong final recorder index or state")
    return int(bool(status & 0x4000))


def mock(directory, variant):
    try:
        from .study import decode
        from .run import read_log
    except ImportError:
        from study import decode
        from run import read_log
    results = {}
    for test in ("recovery", "cancel"):
        text = read_log(directory / (test + ".log"), "chip bench fails=")
        done = re.search(r"chip bench fails=0 cycles=(\d+)", text)
        if not done or "PASS SDRAM timing violations 0" not in text or "FAIL" in text:
            raise ValueError(f"Failed or incomplete {variant}/{test}")
        results[test + "_ticks"] = int(done[1])
        if test == "recovery":
            kb = 12 if "short" in variant.split("-") else 14
            expect = ["PASS FPGA id 64", "PASS package read back by SPI, 0 bad",
                      "PASS vendor update: 300 pages verified, 0 bad",
                      "PASS backup: USB DMA out 4096 bytes, 0 bad",
                      f"PASS buffer {kb} KiB by SPI, 0 bad", f"PASS buffer {kb} KiB by PI, 0 bad"]
            if kb == 12:
                expect.extend(["PASS first retired halfword reads zero",
                               "PASS last retired halfword reads zero", "PASS last retained halfword survives"])
            if variant.startswith("quiet"):
                expect.extend(["PASS absent recorder cannot arm", "PASS former recorder range remains writable"])
            else:
                expect.extend(["PASS lower 4 KiB untouched, 0 bad", "PASS console reset turns it off"])
                results["saturation_lost"] = saturation_lost(text, kb)
            if variant.startswith("state-"):
                expect.extend(["PASS unsupported PI burst rejected", "PASS unsupported PI gap rejected",
                               "PASS trace off clears rejection", "PASS state trace has no PI events"])
                results["rejected_pi_modes"] = 2
            if variant == "state-window-decode-short":
                expect.extend(["PASS legacy origin and initial marker",
                               "PASS legacy leaves lower window alone",
                               "PASS opt-in origin", "PASS opt-in full without loss",
                               "PASS opt-in lower guard", "PASS opt-in first marker",
                               "PASS opt-in last marker", "PASS opt-in disarm restores origin"])
                results.update(extended_events=2560,extended_guard=2048)
            if variant in ("state-pack-decode-short","state-pack-loss-decode-short","state-phase-decode-short"):
                expect.extend("PASS packed "+s for s in (
                    "origin","one pad and marker","pad","odd marker header","arbitrary marker",
                    "odd full","last odd marker","no partial pair","even full","last even marker",
                    "lower guard","disarm origin","console reset"))
                results.update(pack_halfwords=4092,pack_origin=0x1008,pack_odd_limit=4091)
            if variant == "state-time-decode-short":
                expect.extend("PASS time15 "+s for s in (
                    "origin","exactly one pad","marker above 8191","arbitrary marker",
                    "pad delta","pad token","marker flag","marker equals pad token",
                    "full","header guard","value guard","last marker","disarm restores origin"))
                results.update(time15_events=2047,time15_origin=0x1004)
            results.update(buffer_kib=kb, verified_pages=300,
                           trace_events=0 if variant.startswith("quiet") else (kb-4)*256)
        else:
            expect = ["PASS lasting arm survives", "PASS ordinary arm still expires",
                      "PASS console reset clears it", "PASS cfg lock clears it",
                      "PASS 30 cancels, each followed by a good firmware read",
                      "PASS 40 cancels during shared writes, each followed by good MCU memory access and SD read"]
            results.update(cancels=70, faults=len(re.findall(r"^PASS fault \d+:", text, re.M)))
        for mark in expect:
            if mark not in text:
                raise ValueError(f"Missing {variant}/{test}: {mark}")
    joint = decode(read_log(directory / "both64.log"))
    if not joint["valid"] or joint["config"]["mode"] != 3:
        raise ValueError(f"invalid pin control {variant}")
    results.update(pi_words=joint["pi"]["words"], pi_errors=joint["pi"]["bad"],
                   sd_halfwords=joint["sd"]["writes"], head=joint["sd"]["head"],
                   visits=joint["pins"]["visits"], blocked=joint["sd"]["blocked"])
    return results


def compare_spi(root, variants):
    """Decode the optional +READBACK experiment, including reserved offsets."""
    try:
        from .run import read_log
    except ImportError:
        from run import read_log
    reference = None
    records = {}
    for variant in variants:
        text = read_log(root / variant / "readback.log", "READBACK_DONE")
        done = re.search(r"READBACK_DONE fails=0 cycles=(\d+) digest=(\w+)", text)
        regs = re.findall(r"^REG,(\d+),(\w+),(\w+)$", text, re.M)
        if (not done or "FAIL" in text or "PASS 257 sequential reads match" not in text
                or [int(i) for i, _, _ in regs] != [*range(40), 256]
                or any(a != b for _, a, b in regs)):
            raise ValueError(f"Bad readback in {variant}")
        signature = (regs, done[1], done[2])
        if reference is not None and signature != reference:
            raise ValueError("SPI response or pin digest changed")
        reference = signature
        records[variant] = dict(cycles=int(done[1]), digest=done[2],
                                individual=256, sequential=257, errors=0)
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--mock", nargs="+", metavar="VARIANT")
    parser.add_argument("--spi", nargs="+", metavar="VARIANT")
    args = parser.parse_args()
    if args.mock:
        data = {v: mock(args.directory/v, v) for v in args.mock}
        out = dict(variants=data, metrics={v.replace("-", "_") + "_" + k: val
                                          for v, info in data.items() for k, val in info.items()})
    else:
        out = route(args.directory)
    if args.spi:
        out["spi"] = compare_spi(args.directory, args.spi)
        out["metrics"].update(spi_variants=len(out["spi"]), spi_individual=256,
                              spi_sequential=257, spi_errors=0)
    print(json.dumps(out, indent=2))
