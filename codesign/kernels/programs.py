"""Code size, load time and data-memory layouts of every RSP program, for the planner.

programs.json is written by hand from built images and recorded loads; each row says which. A program's load stops the
RSP, and the CPU waits for it. attach() puts both into the jobs of a model description.
"""
from functools import lru_cache
import json
from pathlib import Path

import formula

IMEM = DMEM = 4096
# Console, kernel probe 6 of Jan 1, libdragon's own load, 256 to 4,096 bytes: 1.65 us and 0.00285 us a byte (351 MB/s), at most
# 0.4 us off; the event simulator's transfer formula is 8% faster a byte and leaves out the start. The open tables say 347.
LOAD_START, LOAD_BYTE = 1.65, .00285
# Console, V6 reply of Jan 1 (2,475 loads first word, 54 a later word): 15.9 and 16.3 to 16.7 us for 3,544 or 3,840 B of
# code and 32 B of constants. Less the two transfers above, 1.9 to 3.1 us go to waiting for the halt and to the CPU's steps.
# The same log's six-bit and value loads took 20 to 26 us; that can hold the wait for an earlier launch, so it is not used.
HANDLING = 2.3
LOADED = "console, probe 6 and V6 loads"


def moved(size):
    return LOAD_START + LOAD_BYTE * size if size else 0.


@lru_cache(None)
def table():
    return json.loads(Path(__file__).with_name("programs.json").read_text())


def program(name):
    if name not in table():
        raise KeyError(f"no program {name!r}; add its size to codesign/kernels/programs.json")
    return table()[name]


def load(name):
    """(us, source) to load this program and the constants it comes with."""
    row = program(name)
    return round(HANDLING + moved(row["code"]) + moved(row["data"]), 2), LOADED


def attach(work, use):
    """The description with code size and load time in its jobs. use: {job: program}. A job left out stops."""
    lost = set(work.get("jobs", {})) ^ set(use)
    if lost:
        raise ValueError(f"jobs without a program, or programs without a job: {sorted(lost)}")
    jobs = {name: dict(job, kernel=use[name], code_bytes=program(use[name])["code"], load_us=list(load(use[name])))
            for name, job in work["jobs"].items()}
    return dict(work, jobs=jobs, imem_bytes=IMEM)


def built(name):
    """Data memory of a program as built: bytes, and its regions where they are known."""
    row = program(name)
    regions = row["regions"]
    if regions:
        end = 0
        for label, at, size in regions:
            if at < end or at + size > DMEM:
                raise ValueError(f"{name}: {label} overlaps or leaves data memory")
            end = at + size
    return dict(bytes=sum(size for *_, size in regions) if regions else row["bytes"], regions=regions)


def matrix_layouts(rows, columns, bits, positions):
    """Layouts of one matrix launch worth a choice, smallest first: each one needs more bytes and less time than the last.

    Formula prices. The built program (two weight pages, three positions held) is one of them.
    """
    kept = []
    for us, plan in sorted(formula.matrix_layouts(rows, columns, bits, positions, buffers=(1, 2)), key=lambda row: (row[1]["bytes"], row[0])):
        if not kept or us < kept[-1]["us"] - 1e-9:
            kept.append(dict(us=round(us, 2), standing="formula", **plan))
    return kept


if __name__ == "__main__":
    for name in table():
        print(f"{name:24} {program(name)['code']:5} B  {load(name)[0]:6.2f} us  data memory {built(name)['bytes']:5} B  {', '.join(program(name)['used'])}")
