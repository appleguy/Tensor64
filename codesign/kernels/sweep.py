"""Replay existing kernel fixtures against the corrected instruction scheduler.

Run prepare on the checkout host, schedule on a CPU worker, then replay on
the checkout host. Captured jobs supply expected words and the launch ABI.
"""
import argparse
from collections import defaultdict
from dataclasses import replace
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import event_run
import record

HERE = Path(__file__).resolve().parent
WORK = record.TENSOR64 / "work"
GUEST = record.TENSOR64 / "repo/benchmarks/n64"
LIBRARY = WORK / "kernel-library"
EVIDENCE = LIBRARY / "rspl/sweep"
SCRATCH = os.environ.get("T64_SWEEP_SCRATCH", "/Volumes/NVM/agent-work/t64-rspl-sweep")
event_run.SCRATCH = f"{SCRATCH}/replay.tape"


def assemble(source, *defines, host=event_run.HOST):
    data = source.read_bytes() if isinstance(source, Path) else source.encode()
    tools = record.TOOLS
    flags = shlex.join(["-pipe", "-march=mips1", "-mabi=32", "-Wa,--fatal-warnings", "-nostartfiles", "-nostdlib",
                        f"-I{tools}/mips64-elf/include", *(f"-D{x}" for x in defines)])
    script = (f"mkdir -p {SCRATCH} && cat > {SCRATCH}/source.S && "
              f"TMPDIR={SCRATCH} {tools}/bin/mips64-elf-gcc {flags} -c {SCRATCH}/source.S -o {SCRATCH}/kernel.o && "
              f"{tools}/bin/mips64-elf-objcopy -O binary -j .text {SCRATCH}/kernel.o {SCRATCH}/kernel.bin && "
              f"cat {SCRATCH}/kernel.bin")
    return subprocess.run(["fleet-ssh", host, script], input=data, capture_output=True, check=True).stdout


def fixtures(captured_only=False):
    captured = event_run.bundle(record.CAPTURED)
    programs = [("V6 console capture", p) for p in captured]
    programs += [("260M/library probe 1", p) for p in event_run.bundle(LIBRARY / "probe-1")]
    programs += [("library probe 4", p) for p in event_run.bundle(LIBRARY / "probe-4")
                 if p.name.startswith(("scan ", "early ", "solved "))]
    programs += [("library probe 3", p) for p in event_run.bundle(LIBRARY / "probe-3")
                 if p.name.startswith("solved ") and
                 p.name not in {a.name for _, a in programs}]
    if captured_only:
        return programs

    record.assemble = assemble
    record.router.SOURCE = GUEST / "tinybrain_staged_native/router_stage.S"
    record.q8_band.SOURCE = GUEST / "tinybrain_packed_kernels/value_rsp.S"
    tile = assemble(GUEST / "v6_value_rsp/rsp.S", "T64_Q8_RUNTIME_GROUPS=1")
    programs += [("Q8 tile integer reference", record.q8_tile(tile, groups)) for groups in range(1, 9)]
    programs += [("Q8 band integer/reference replay", p) for p in record.q8_bands(captured)]
    programs += [("Q8 full scan differential", p) for p in record.word_scan()]
    programs += [("Q8 router integer reference", record.router.program(
        assemble(record.router.source(cols, rows)), cols, rows)) for cols, rows in ((768, 24), (512, 36))]

    sys.path[:0] = [str(HERE / "rspl"), str(HERE / "two_step")]
    from check_attention import Shape, fixture, score_cases
    import kernel
    import rescore

    scores = LIBRARY / "rspl/followup/scores/best.bin"
    layout = Shape(64, 4)
    cases = score_cases(layout, HERE / "attention/check.c", EVIDENCE)
    programs += [("RSPL scores integer reference", fixture(
        f"scores {key}", layout, scores.read_bytes(), *case)) for key, case in cases.items()]

    for cols in (256, 384, 512, 768):
        where = kernel.shape(cols)
        code = assemble(kernel.program(where, kernel.loop()))
        programs.append(("two-step first pass integer reference", kernel.test_program(where, code)))
    for cols in (256, 384, 512, 768):
        where = rescore.shape(cols)
        code = assemble(rescore.program(where, rescore.loop()))
        programs.append(("two-step rescore integer reference", rescore.test_program(where, code)))
    return programs


def group_cases(programs):
    groups = {}
    for source, program in programs:
        group = groups.setdefault(program.imem, [])
        group.append((source, program))
    return {f"{number:02d}": cases for number, cases in enumerate(groups.values())}


def case_data(programs):
    # Persist inputs and oracle words for reproducibility without repeating capture images.
    return dict(imem=programs[0][1].imem.hex(), entries=sorted({p.pc for _, p in programs}),
                cases=[dict(source=source, name=p.name, pc=p.pc, status=p.status, command=p.command,
                            dmem=p.dmem.hex(), inputs=[[a, b.hex()] for a, b in p.inputs],
                            outputs=[[kind, a, b.hex()] for kind, a, b in p.outputs]) for source, p in programs])


def replay_cases(case):
    return [event_run.Program(r["name"], bytes.fromhex(case["imem"]), bytes.fromhex(r["dmem"]),
                              r["pc"], [(a, bytes.fromhex(b)) for a, b in r["inputs"]],
                              [(p, a, bytes.fromhex(b)) for p, a, b in r["outputs"]],
                              r["status"], r["command"]) for r in case["cases"]]


def batch_run(programs):
    # The runner stops on the first wrong word. Split a rejected batch so a
    # single bad candidate cannot suppress the remaining independent results.
    if not programs:
        return {}
    try:
        return event_run.run(programs)
    except RuntimeError as exc:
        if len(programs) == 1:
            return {programs[0].name: {"error": str(exc)}}
        middle = len(programs) // 2
        return batch_run(programs[:middle]) | batch_run(programs[middle:])


def image_with_changes(image, changes):
    words = [image[i:i+4] for i in range(0, len(image), 4)]
    result = list(words)
    for change in changes:
        start = change["first"]
        replacements = change["order"]
        result[start:start+len(replacements)] = [words[i] for i in replacements]
    return b"".join(result)


def write_winner(folder, image):
    from sweep_schedule import branch, decode, raw_words

    folder.mkdir(parents=True, exist_ok=True)
    lines = [".set noreorder", ".text"]
    for index, word in enumerate(raw_words(image)):
        control = branch(word, index)
        listing = control[0] if control else decode(word)
        lines.append(f"    .word 0x{word:08x}  # {index*4:03x} {listing or ''}".rstrip())
    source = "\n".join(lines) + "\n"
    if assemble(source) != image:
        raise ValueError("Winner source did not reassemble to the same bytes")
    (folder / "kernel.S").write_text(source)
    (folder / "kernel.bin").write_bytes(image)


def replay(data, schedule, contract):
    missing = sorted(data.keys() - schedule.keys())
    if missing:
        raise ValueError(f"No schedule records for image keys: {', '.join(missing)}")
    output = EVIDENCE / contract
    output.mkdir(parents=True, exist_ok=True)
    results = []
    for key, cases in data.items():
        original = replay_cases(cases)
        baseline = [replace(p, name=f"base {i}") for i, p in enumerate(original)]
        before = batch_run(baseline)
        changes = schedule[key]
        original_image = original[0].imem
        variants = [("all", changes)] if changes else []
        if len(changes) > 1:
            variants += [(f"block-{c['first']*4:03x}", [c]) for c in changes]
        results_by_case = defaultdict(list)
        rejected_by_case = defaultdict(list)
        for candidate, variant in variants:
            image = image_with_changes(original_image, variant)
            arms = [replace(p, name=f"{candidate} {i}", imem=image) for i, p in enumerate(original)]
            measured = batch_run(arms)
            failures = {original[i].name: measured[arm.name]["error"] for i, arm in enumerate(arms)
                        if "error" in measured[arm.name] and "us" in before[baseline[i].name]}
            for i, p in enumerate(arms):
                if failures:
                    rejected_by_case[i].append(dict(candidate=candidate, errors=failures))
                elif "us" in measured[p.name]:
                    results_by_case[i].append(dict(candidate=candidate, result=measured[p.name]))
        for candidate, variant in variants:
            diffs = [(row["result"].get("us", float("inf")) - before[p.name]["us"])
                     for i, p in enumerate(baseline) if "us" in before[p.name]
                     for row in results_by_case[i] if row["candidate"] == candidate]
            passed = sum("us" in before[p.name] for p in baseline)
            if len(diffs) == passed and any(d < 0 for d in diffs):
                write_winner(output / "winners" / key / candidate, image_with_changes(original_image, variant))
        for i, (r, p) in enumerate(zip(cases["cases"], baseline)):
            results.append(dict(image=key, name=r["name"], source=r["source"], bytes=len(p.imem),
                                before=before[p.name], candidates=results_by_case[i], rejected=rejected_by_case[i]))
        (output / "replay.json").write_text(json.dumps(results, indent=2) + "\n")
        write_table(results, output)
        print(f"{key}: {len(original)} baselines, {len(variants)} candidates", flush=True)


def write_table(results, output):
    rows = ["# Corrected CP-SAT kernel sweep",
            "", "Ares console-3b, idle bus. Cycles are start to halt at 62.5 MHz.",
            "", "| Fixture | Source | Before cycles | Fastest exact cycles | Exact words | IMEM B | Image |",
            "|---|---|---:|---:|---:|---:|---|"]
    def cycles(result):
        return f"{result['us'] * 62.5:.3f}".rstrip("0").rstrip(".") if "us" in result else "—"
    for row in results:
        before = row["before"]
        eligible = [c for c in row["candidates"] if "us" in c["result"]]
        candidate = min(eligible, key=lambda c: c["result"]["us"], default=None)
        won = candidate is not None and candidate["result"]["us"] < before.get("us", 0)
        use = candidate["result"] if won else before
        name = row["name"]
        image = f"{row['image']}/{candidate['candidate']}" if won else "baseline"
        rows.append(f"| {name} | {row['source']} | {cycles(before)} | {cycles(use)} | "
                    f"{use.get('words', '—')} | {row['bytes']} | {image} |")
    (output / "TABLE.md").write_text("\n".join(rows) + "\n")


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("mode", choices=("prepare", "replay"))
    args.add_argument("data", type=Path)
    args.add_argument("--schedule", type=Path)
    args.add_argument("--captured-only", action="store_true")
    args.add_argument("--contract", default="capture")
    args.add_argument("--only-planned", action="store_true", help="explicitly replay only keys present in the schedule")
    got = args.parse_args()
    if got.mode == "prepare":
        groups = group_cases(fixtures(got.captured_only))
        data = {key: case_data(cases) for key, cases in groups.items()}
        got.data.write_text(json.dumps(data, separators=(",", ":")) + "\n")
        got.data.with_suffix(".imem.json").write_text(json.dumps({
            key: {k: d[k] for k in ("imem", "entries")} for key, d in data.items()}) + "\n")
        print(f"{sum(len(d['cases']) for d in data.values())} fixtures across {len(data)} distinct images")
    else:
        data, plan = (json.loads(path.read_text()) for path in (got.data, got.schedule))
        if got.only_planned:
            data = {key: case for key, case in data.items() if key in plan}
        replay(data, plan, got.contract)


if __name__ == "__main__":
    main()
