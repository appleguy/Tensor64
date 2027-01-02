"""Run every known RSP program and write costs.json. Use: python3 record.py

The captured V6 programs also have console times. Programs assembled here use
fixtures with plain integer references. Add a shape by replaying its own program.
measured.tsv holds console times of programs made elsewhere, and of CPU work; a row
whose name is already here adds its console time, if the program is the same.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import json
import random
import struct
import subprocess
import sys
import zlib

from event_run import HOST, RULES, Program, bundle, run, words
import q8_band
import router

HERE = Path(__file__).resolve().parent
TENSOR64 = Path("/Volumes/sNVM/workspaces/Tensor64")
CAPTURED = TENSOR64 / "work/grounding/events/card-133/probe"
CONSOLE = [Path("/Volumes/sNVM/agent-work/t64-kernels/rsp-probe/score-console-v11.tsv"),
           TENSOR64 / "work/kernel-library/probe-1/console.tsv"]
TOOLS = "/Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain"
COUNT_PER_US = 46.875
RSP_MHZ = 62.5
LARGE = TENSOR64 / "work/kernel-library/large-launch-blocks.tsv"
SCAN = [TENSOR64 / "repo/benchmarks/n64/word_scan", Path("/Volumes/sNVM/agent-work/rsp-scan/benchmarks/n64/word_scan")]
TABLE = TENSOR64 / "work/kernel-library/COSTS.md"


def assemble(source, *defines, host=HOST):
    """Instruction memory of one RSP source, a file or its text."""
    data = source.read_bytes() if isinstance(source, Path) else source.encode()
    work = "/Volumes/NVM/agent-work/t64-causal/kernel-build"
    flags = " ".join(["-march=mips1", "-mabi=32", "-Wa,--fatal-warnings", "-nostartfiles", "-nostdlib",
                      f"-I{TOOLS}/mips64-elf/include", *(f"-D{x}" for x in defines)])
    script = (f"mkdir -p {work} && cat > {work}/a.S && {TOOLS}/bin/mips64-elf-gcc {flags} -c {work}/a.S -o {work}/a.o && "
              f"{TOOLS}/bin/mips64-elf-objcopy -O binary -j .text {work}/a.o {work}/a.bin && cat {work}/a.bin")
    done = subprocess.run(["fleet-ssh", host, script], input=data, capture_output=True)
    if done.returncode or not done.stdout:
        raise RuntimeError(done.stderr.decode())
    return done.stdout


def q8_tile(code, groups, seed=1):
    """Eight rows by 32 x groups inputs, signed 8-bit weights, 12-bit inputs; one 24-bit-aligned sum a row and group."""
    pick, dmem, answer = random.Random(seed), bytearray(4096), b""
    for group in range(groups):
        sums = [0] * 8
        for column in range(32):
            value = pick.randint(-2047, 2047)
            weights = [pick.randint(-127, 127) for _ in range(8)]
            struct.pack_into(">8b", dmem, 256 * group + 8 * column, *weights)
            struct.pack_into(">h", dmem, 0x800 + 64 * group + 2 * column, value)
            sums = [total + weight * value for total, weight in zip(sums, weights)]
        scaled = [total << 8 for total in sums]
        answer += struct.pack(">16H", *[x >> 16 & 0xffff for x in scaled], *[x & 0xffff for x in scaled])
    struct.pack_into(">I", dmem, 0xc00, groups)
    return Program(f"q8 tile 8x{32 * groups}", code, bytes(dmem), outputs=[("dmem", 0xa00, answer)])


def q8_bands(captured, seed=3):
    """64 rows by 256 to 768 inputs. The answer is the program's own, accepted only if it is the plain sum to 1 part in 50,000."""
    constants = next(p for p in captured if p.name == "attention-q8-v-projection").dmem[0xfe0:0xff0]
    pick, programs, plain = random.Random(seed), [], []
    for whole in (False, True):
        for columns in range(256, 769, 128):
            code = assemble(q8_band.source(columns, whole))
            weights = [[pick.randint(-127, 127) for _ in range(columns)] for _ in range(64)]
            scales = [[pick.randint(2 << 10, (9 << 10) - 1) if whole else pick.randint(3 << 10, (8 << 10) - 1)
                       for _ in range(columns // 32)] for _ in range(64)]
            inputs = [pick.randint(-2047, 2047) for _ in range(columns)]
            alpha = [pick.randint(20, 8000) for _ in range(columns // 32)]
            kind = "whole-number" if whole else "half-float"
            programs.append(q8_band.program(f"q8 band 64x{columns}, {kind} scales", code, constants,
                                            q8_band.pack(weights, scales, columns, whole), inputs, alpha, bytes(256)))
            plain.append(q8_band.reference(weights, scales, inputs, alpha, columns))
    for program, want, (name, got) in zip(programs, plain, words(programs).items()):
        sums = struct.unpack(">64i", got)
        if max(abs(a - b / 4) for a, b in zip(sums, want)) > max(map(abs, sums)) / 50000:
            raise RuntimeError(f"{name}: not the plain sum")
        program.outputs = [("rdram", q8_band.RESULT, got)]
    return programs


def word_scan(seed=2):
    """128 rows x 512 inputs where no row can win, and 2 and 6 rows that all need the exact sum."""
    folder = next(path for path in SCAN if path.exists())
    text = subprocess.run(["python3", "-B", "build.py", "q8n", "512", "32000"], cwd=folder, capture_output=True, text=True, check=True).stdout
    code, pick, block, fixed_at, raw_at = assemble(text), random.Random(seed), 0x100000, 0x200000, 0x210000
    state = [pick.gauss(0, 1) for _ in range(512)]
    unit = 8191 / max(map(abs, state))
    fixed = b"".join(struct.pack(">h", int(x * unit + (-.5 if x < 0 else .5))) for x in state)
    table = b"".join(struct.pack(">f", float(x if x < 128 else x - 256))[:2] for x in range(256))

    def row():
        return b"".join(struct.pack("<H", pick.randint(4 << 10, (8 << 10) - 1)) + bytes(pick.randint(0, 255) for _ in range(32))
                        for _ in range(16))

    def program(name, rows, data, first, decided):
        dmem = bytearray(4096)
        dmem[0xd80:0xf80] = table
        struct.pack_into(">8I", dmem, 0xf80, block, first, rows, fixed_at, raw_at, 7, 0, 0)
        if decided:  # Two earlier rows already beat anything in this block.
            struct.pack_into(">4i2i", dmem, 0xfa0, 0x60000000, 1, 0x5fffffff, 2, 0x3fffffff, 0x3fffffff)
        return Program(name, code, bytes(dmem), inputs=[(block, data), (fixed_at, fixed), (raw_at, struct.pack(">512f", *state))],
                       outputs=[("dmem", 0xf9c, bytes(4)), ("dmem", 0xfa0, bytes(32))])
    same = row()
    programs = [program("q8 word scan 128x512, no exact sums", 128, b"".join(row() for _ in range(128)), 128, True),
                program("q8 word scan 2x512, 2 exact sums", 2, same * 2, 0, False),
                program("q8 word scan 6x512, 6 exact sums", 6, same * 6, 0, False)]
    for program, exact, (name, got) in zip(programs, (0, 2, 6), words(programs).items()):
        seen = struct.unpack(">9i", got)
        if seen[0] != 1 or seen[7] != exact:
            raise RuntimeError(f"{name}: status {seen[0]}, {seen[7]} exact sums")
        program.outputs = [("dmem", 0xf9c, got[:4]), ("dmem", 0xfa0, got[4:])]
    return programs


def whole_matrices():
    """One launch for a whole matrix, run by its author with the same rules: time, and bytes per 64-row block."""
    rows = {}
    for line in csv.DictReader(LARGE.open(), delimiter="\t"):
        name = f'q8 matrix {line["rows"]}x{line["columns"]}, {line["positions"]} positions'
        row = rows.setdefault(name, {})
        call = row.setdefault(line["launch"], dict(us=int(line["launch_clk"]) / RSP_MHZ, blocks=[]))
        call["blocks"].append([round(int(line["begin_clk"]) / RSP_MHZ, 3), round(int(line["elapsed_clk"]) / RSP_MHZ, 3),
                               int(line["weight_B"]) + int(line["input_B"]), int(line["output_B"])])
    out = {}
    for name, calls in rows.items():
        first, *rest = calls.values()
        if any(other != first for other in rest):
            raise RuntimeError(f"{name}: same shape, different times")
        out[name] = dict(program="matrix_launch/launch.py, branch rsp-large-launch; real inputs, author's run", code_id="9b7e91f0",
                         event=dict(us=round(first["us"], 3), rules=RULES), blocks=first["blocks"])
    return out


def rspl_programs():
    """First-pass scan and standalone halfword-key attention scoring launches."""
    sys.path[:0] = [str(HERE / "rspl"), str(HERE / "two_step")]
    import kernel
    from attention_compare import unrolled_rspl
    from check_attention import Shape, driver, fixture, rspl_body, score_cases
    from tooling import compile_rs

    folder = TENSOR64 / "work/kernel-library/rspl/prices"
    folder.mkdir(parents=True, exist_ok=True)
    scan = "scan first pass 256x512"
    where = kernel.shape(512)
    programs = [kernel.test_program(where, assemble(kernel.program(where, kernel.loop())), name=scan)]
    notes = {scan: "codesign/kernels/two_step/kernel.py, modulo CP-SAT, integer scores and flags"}

    shape = Shape(64, 4)
    source = unrolled_rspl(shape.dim, folder=folder)
    listing = compile_rs(source, "scores", reorder=True, folder=folder)
    code = assemble(driver(shape, rspl_body(listing)))
    cases = score_cases(shape, HERE / "attention/check.c", folder)
    for count in (8, 24, 64, 128):
        name = f"attention score {shape.queries} queries, {count} positions"
        programs.append(fixture(name, shape, code, *cases[f"c-{count}"]))
        notes[name] = ("codesign/kernels/rspl/attention_score.rspl, unrolled, int16 keys, "
                       "64 features, Q16 scores, first version with serialized transfers")
    return programs, notes


def add_measured(rows):
    """Add the console times of measured.tsv. CPU work has a console time only."""
    for line in csv.DictReader((HERE / "measured.tsv").open(), delimiter="\t"):
        name, seen = line["name"], dict(us=float(line["console_us"]), source=line["source"])
        if name not in rows:
            rows[name] = dict(program=line["program"], processor=line["processor"])
            if line["processor"] == "RSP":
                rows[name].update(code_id=line["code_id"], event=dict(us=float(line["event_us"]), rules=RULES),
                                  bytes_moved=int(line["bytes"]))
        elif rows[name].get("code_id", "") != line["code_id"]:
            raise RuntimeError(f"{name}: measured on another program")
        rows[name]["console"] = seen


def write_table(rows):
    lines = ["# What each RSP program costs", "",
             "Written by `repo/codesign/kernels/record.py`; do not edit. Start to halt, its own memory transfers included, no other bus traffic.",
             f"Event time: the program's real instructions in the emulator with the {RULES} rules. Difference: event against console.", "",
             "| Program | Standing | Event us | Console us | Difference | Loads and stores | Bytes |", "|---|---|---:|---:|---:|---:|---:|"]
    for name, row in rows.items():
        seen = row.get("console", {}).get("us")
        event = row.get("event", {}).get("us")
        count = len(row["transfers"]) if "transfers" in row else ""
        size = (sum(b[2] + b[3] for b in row["blocks"]) if "blocks" in row
                else sum(t[3] for t in row["transfers"]) if "transfers" in row else row.get("bytes_moved", ""))
        lines.append(f'| {name} | {"console" if seen else "event"} | {f"{event:.1f}" if event else ""} | {f"{seen:.1f}" if seen else ""} | '
                     f'{f"{100 * (event / seen - 1):+.1f}%" if seen and event else ""} | {count} | {size} |')
    lines += ["", "The transfer rules were set with some of the console programs above, so unseen shapes are the real test.", "",
              "Author: t64-sim, Claude Opus 5.6, session 2a9e64f1-3045-4107-9a93-fa38059a35d3", ""]
    TABLE.write_text("\n".join(lines))


def console_name(name):
    """A program's name as the console log writes it."""
    return name.replace(",", "").replace(" ", "-")


def console_times():
    times = {}
    for path in CONSOLE:
        for line in path.read_text().splitlines():
            part = line.split()
            if len(part) > 6 and part[1] == "0":  # Arm 0: cartridge bus idle.
                times[part[0]] = float(part[3]) / COUNT_PER_US, path.name
    return times


def existing_programs():
    captured, source = bundle(CAPTURED), TENSOR64 / "repo/benchmarks/n64/v6_value_rsp/rsp.S"
    code = assemble(source, "T64_Q8_RUNTIME_GROUPS=1")
    tiles = [q8_tile(code, groups) for groups in range(1, 9)]
    bands, scans = q8_bands(captured), word_scan()
    routers = [router.program(assemble(router.source(columns, rows)), columns, rows) for columns, rows in ((768, 24), (512, 36))]
    notes = {p.name: "captured from the V6 reply; its exact inputs" for p in captured}
    notes.update({p.name: "benchmarks/n64/v6_value_rsp/rsp.S, T64_Q8_RUNTIME_GROUPS; made-up inputs" for p in tiles})
    notes.update({p.name: "q8_band.py from value_rsp.S; made-up inputs, checked against plain sums" for p in bands})
    notes.update({p.name: "word_scan/build.py q8n 512 32000; made-up rows and state" for p in scans})
    notes.update({p.name: "router.py from router_stage.S; made-up inputs, answers exact" for p in routers})
    return [*captured, *tiles, *bands, *scans, *routers], notes


def record_programs(programs, notes, console, rspl_names):
    rows = {}
    for program, result in zip(programs, run(programs).values()):
        row = dict(program=notes[program.name], code_id=f"{zlib.crc32(program.imem):08x}",
                   event=dict(us=round(result["us"], 3), rules=RULES, output_words_exact=result["words"]))
        if program.name in rspl_names:
            row["event"].update(bus="idle", source="Ares event emulator")
        if (seen := console.pop(console_name(program.name), None)):
            row["console"] = dict(us=round(seen[0], 3), source=f"{seen[1]}, bus idle")
        row["transfers"] = [[round(t["start_us"], 3), round(t["us"], 3), "store" if t["to_rdram"] else "load", t["bytes"]]
                            for t in result["transfers"]]
        rows[program.name] = row
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rspl-only", action="store_true", help="refresh only the scan and score costs")
    parser.add_argument("--measured-only", action="store_true", help="only add measured.tsv; runs no program")
    args = parser.parse_args()
    output = HERE / "costs.json"
    if args.measured_only:
        rows = json.loads(output.read_text())
    elif args.rspl_only:
        new_programs, new_notes = rspl_programs()
        rows = json.loads(output.read_text())
        rows.update(record_programs(new_programs, new_notes, {}, new_notes))
    else:
        new_programs, new_notes = rspl_programs()
        programs, notes = existing_programs()
        console = console_times()
        rows = record_programs(programs, notes, console, {})
        new_rows = record_programs(new_programs, new_notes, console, new_notes)
        if console:
            raise RuntimeError(f"console times without a program: {sorted(console)}")
        rows.update(whole_matrices())
        rows.update(new_rows)
    add_measured(rows)
    lines = ",\n".join(f" {json.dumps(name)}: {json.dumps(row)}" for name, row in rows.items())
    output.write_text("{\n" + lines + "\n}\n")
    write_table(rows)
    for name, row in rows.items():
        seen, event = row.get("console", {}).get("us"), row.get("event", {}).get("us")
        print(f"{name:28}" + (f" event {event:8.3f} us" if event else "") + (f"  console {seen:8.3f}" if seen else "")
              + (f"  {100 * (event / seen - 1):+.1f}%" if seen and event else ""))


if __name__ == "__main__":
    main()
