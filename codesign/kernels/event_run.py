"""Play RSP programs alone in the timing emulator and return what they do and when.

A program is its real instruction and data memory, the RDRAM it reads and the
output it must produce. Nothing is scaled from another shape: a new shape is run.
Each answer has the time from start to halt and every transfer as its own event,
so a whole-model simulation can play the transfers against other bus work.

Needs the runner built by work/grounding/events/card-133/kernel-run-build.py
(Ares b21f5349 with the console-3 timing rules). Against 16 captured V6 programs
timed on the console, bus idle: -2.8 to +0.7 percent, all output words exact. The transfer rules were
set with some of those same programs, so the next unseen shapes are the real test.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import struct
import subprocess

HOST = "mac.local"
RUNNER = "/Volumes/NVM/T64-build/console-3-kernel/imagec"
ROM = "/Volumes/NVM/T64-build/t64-kernels-scout-ax-q133min-a1/full.z64"  # Only starts the emulator.
SCRATCH = "/Volumes/NVM/agent-work/t64-causal/kernel-run.tape"
TICKS_PER_US = 187.5
RULES = "console-3b"  # Results carry this name; a better timing rule makes them stale.
MAGIC = 0x52535031


@dataclass
class Program:
    name: str
    imem: bytes
    dmem: bytes
    pc: int = 0
    inputs: list = field(default_factory=list)   # (RDRAM address, bytes)
    outputs: list = field(default_factory=list)  # ("rdram" or "dmem", address, expected bytes)
    status: int = 3
    command: int = 2701

    def tape(self):
        def words(*values):
            return struct.pack(f">{len(values)}I", *values)
        for name in ("imem", "dmem"):
            if len(getattr(self, name)) > 4096:
                raise ValueError(f"{self.name}: {name} is over 4,096 bytes")
        rows = [*self.inputs, *((a, b) for _, a, b in self.outputs)]
        if any(address % 4 or len(data) % 4 for address, data in rows):
            raise ValueError(f"{self.name}: inputs and outputs need whole words")
        out = words(MAGIC, self.pc, self.status, self.command, len(self.inputs), len(self.outputs))
        out += self.imem.ljust(4096, b"\0") + self.dmem.ljust(4096, b"\0")
        for address, data in self.inputs:
            out += words(address, len(data)) + data
        for place, address, data in self.outputs:
            out += words({"dmem": 0, "rdram": 1}[place], address, len(data)) + data
        return out


def bundle(folder):
    """Programs of a captured job bundle (probe-jobs.json and probe-jobs.bin)."""
    folder = Path(folder)
    index, data = json.loads((folder / "probe-jobs.json").read_text()), (folder / "probe-jobs.bin").read_bytes()

    def span(row):
        return data[row["offset"]:row["offset"] + row["bytes"]]
    programs = []
    for job in index["jobs"]:
        dmem = bytearray(span(job["dmem"]))
        for row in job["relocations"]:
            struct.pack_into(">I", dmem, row["dmem_offset"], row["value"])
        programs.append(Program(job["id"], span(index["imem_pages"][job["imem"]]), bytes(dmem), job["pc"],
                                [(row["address"], span(row)) for row in job["inputs"]],
                                [(row["device"], row["address"], span(row)) for row in job["outputs"]],
                                job["status_at_launch"], job["status_write"]))
    return programs


def occupied(bytes_):
    """How long one row of a data-memory transfer keeps the engine, us: the rule the runner steps by.

    The runner's own row prints 8 bytes a clock, which is not what it charges."""
    return ((375 * bytes_ + 815) // 816 + 24) / TICKS_PER_US


def parse(names, text):
    result = {name: dict(rules=RULES, transfers=[]) for name in names}
    for line in text.splitlines():
        part = line.split(",")
        if line.startswith("KERNEL,DMA,"):
            index, at, clocks, write, imem = map(int, part[2:7])
            result[names[index]]["transfers"].append(dict(
                start_us=at / TICKS_PER_US, us=clocks / TICKS_PER_US if imem else occupied(int(part[9])), to_rdram=bool(write),
                memory="imem" if imem else "dmem", sp=int(part[7], 16), rdram=int(part[8], 16), bytes=int(part[9])))
        elif line.startswith("KERNEL,END,"):
            index, ticks, words, wrong = map(int, part[2:6])
            result[names[index]].update(us=ticks / TICKS_PER_US, words=words, wrong=wrong)
    return result


def words(programs, host=HOST, runner=RUNNER):
    """What each program really wrote to its output places, for making or comparing answers."""
    subprocess.run(["fleet-ssh", host, f"cat > {SCRATCH}"], input=b"".join(p.tape() for p in programs), check=True)
    done = subprocess.run(["fleet-ssh", host, f"T64_KERNEL_WORDS=1 T64_KERNEL_REPLAY={SCRATCH} {runner} {ROM} 1"],
                          capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if done.returncode:
        raise RuntimeError(f"runner stopped with {done.returncode}")
    found = {program.name: b"" for program in programs}
    for line in done.stderr.splitlines():
        if line.startswith("KERNEL,WORD,"):
            part = line.split(",")
            found[programs[int(part[2])].name] += bytes.fromhex(part[5])
    return found


def run(programs, host=HOST, runner=RUNNER):
    names = [program.name for program in programs]
    if len(set(names)) != len(names):
        raise ValueError("program names must differ")
    subprocess.run(["fleet-ssh", host, f"cat > {SCRATCH}"], input=b"".join(p.tape() for p in programs), check=True)
    done = subprocess.run(["fleet-ssh", host, f"T64_KERNEL_REPLAY={SCRATCH} {runner} {ROM} 1"],
                          capture_output=True, text=True, stdin=subprocess.DEVNULL)
    result = parse(names, done.stderr)
    for name, row in result.items():
        if row.get("wrong") or "us" not in row:
            # The runner stops at the first program with a wrong word or no halt.
            raise RuntimeError(f"{name}: {row.get('wrong', 'no')} wrong output words or no halt (exit {done.returncode})")
    return result
