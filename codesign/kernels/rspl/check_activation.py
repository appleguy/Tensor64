"""Build and replay the gated SiLU and 128-column coding kernel."""
import argparse
import json
import math
from pathlib import Path
import re
import struct
import subprocess

import numpy as np

from tooling import HERE, assemble, compile_rs, event_run, instructions, run
from probe_list import write as probe_write

GROUP = 128
COMMAND = 0xfe0
DMEM_BYTES = 1040 + 2 * 1024 + 272 + 80 + 32


def sigmoid_table():
    return [min(round(32768 / (1 + math.exp(16 - index / 16))), 32767) for index in range(513)]


def sigmoid_error(table):
    # Value selected by floor conversion to Q15 is constant over each interval.
    # Evaluate both limits, including table/clamp switches, since sigmoid increases.
    q = np.arange(-524288, 524288, dtype=np.int64)
    index, frac = np.divmod(q + 524288, 2048)
    samples = np.asarray(table)
    exact = samples[index] * (2048 - frac) + samples[index + 1] * frac
    actual = ((exact + 1024) >> 11) / 32768
    ends = [1 / (1 + np.exp(-(q + bound) / 32768)) for bound in (0, 1)]
    return max(np.max(np.abs(actual - end)) for end in ends)


def machine_source(folder):
    compiled = compile_rs(HERE / "activation.rspl", "activation-vector", folder=folder)
    vector = "activation_products:\n" + "\n".join(instructions(compiled, "activation_products"))
    return "\n".join(((HERE / "activation.S").read_text(), vector, (HERE / "fixed.S").read_text()))


def fixture(check, imem, table, count, seed, ge, ue, edge, name):
    output = subprocess.check_output([str(check), str(seed), str(count), str(ge), str(ue), str(edge)], text=True)
    gate, up, want = bytearray(), bytearray(), bytearray()
    for line in output.splitlines():
        kind, *numbers = line.split()
        values = tuple(map(int, numbers))
        if kind == "result":
            want += struct.pack(">128h4i", *values, 0, 0)
        else:
            target = {"gate": gate, "up": up}[kind]
            target += struct.pack(">128i", *values)
    gate_at, up_at, out_at = 0x200000, 0x210000, 0x220000
    dmem = bytearray(4096)
    dmem[:1026] = struct.pack(">513H", *table)
    struct.pack_into(">4I2i", dmem, COMMAND, gate_at, up_at, out_at, len(gate) // 512, ge, ue)
    return event_run.Program(name, imem, bytes(dmem), inputs=[(gate_at, bytes(gate)), (up_at, bytes(up))],
                             outputs=[("rdram", out_at, bytes(want))])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--pc-reference", type=Path, help="cross-check the original PC sigmoid samples")
    got = parser.parse_args()
    count = json.loads(got.model.read_text())["geometry"]["expert_width"]
    folder = got.folder
    folder.mkdir(parents=True, exist_ok=True)
    table = sigmoid_table()
    if got.pc_reference:
        source = got.pc_reference.read_text().split("sig_table[513] = {", 1)[1].split("}", 1)[0]
        if table != [int(n) for n in re.findall(r"\d+", source)]:
            raise ValueError("sigmoid samples differ from the PC reference")
    (folder / "sigmoid.bin").write_bytes(struct.pack(">513H", *table).ljust(1040, b"\0"))
    listing = machine_source(folder)
    code = assemble(listing)
    (folder / "activation-linked.S").write_text(listing)
    (folder / "activation.bin").write_bytes(code)
    check = folder / "activation-ref"
    subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", str(HERE / "activation_ref.c"), "-lm", "-o", str(check)], check=True)
    name = f"gated-SiLU-{count}"
    cases = [(count, 17, -22, -23, 0, name), (count, 39, -26, -21, 0, "mixed-exponents"),
             (count, 4, -20, -23, 1, "rails-and-knots"), (count, 9, -14, -27, 1, "left-shift"),
             (count, 9, 16, 16, 1, "largest-exponents"), (count, 9, -46, -46, 1, "smallest-exponents"),
             (count, 7, -22, -23, 2, "zero"), (1, 71, -23, -23, 0, "one-value"),
             (129, 91, -24, -25, 0, "partial-last-group")]
    jobs = [fixture(check, code, table, *case) for case in cases]
    results = run(jobs)
    print(json.dumps({"imem": len(code), "dmem_live": DMEM_BYTES, "max_sigmoid_error": sigmoid_error(table),
                      "cycles": {key: round(row["us"] * 62.5) for key, row in results.items()}}, indent=2))
    (folder / "events.json").write_text(json.dumps(results, indent=2) + "\n")
    probe = [jobs[0], jobs[2]]
    probe_write(probe, {p.name: (COMMAND, COMMAND + 4, COMMAND + 8) for p in probe},
                {p.name: results[p.name]["us"] for p in probe}, folder / "probe")


if __name__ == "__main__":
    main()
