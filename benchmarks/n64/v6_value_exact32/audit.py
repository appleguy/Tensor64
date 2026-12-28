"""Audit linked control identity, cache addresses, and scheduled VR4300 instructions."""
from collections import Counter
from pathlib import Path
import re
import subprocess
import sys

SDK = Path.home() / ".local/share/n64-toolchain/bin"
BAND_PAIRS = 64 // 2 * 24
EXPECTED_DATA = dict(activation_pair=0x8002DCC0, current=0x8002FCC0, __bss_end=0x80040500)
OP = re.compile(r"^([0-9a-f]+):[ \t]+([0-9a-f]{8})[ \t]+([\w.]+)[ \t]*(.*)$", re.M)


def symbols(elf):
    lines = subprocess.check_output([SDK / "mips64-elf-nm", "-n", "-S", elf], text=True)
    return {parts[-1]: int(parts[0], 16) for line in lines.splitlines()
            if len(parts := line.split()) >= 3 and re.fullmatch("[0-9a-f]+", parts[0])}


def instructions(elf, start, end):
    listing = subprocess.check_output(
        [SDK / "mips64-elf-objdump", "-dz", f"--start-address={start}", f"--stop-address={end}", elf],
        text=True)
    rows = [(int(at, 16), word, op, operands) for at, word, op, operands in OP.findall(listing)]
    assert [row[0] for row in rows] == list(range(start, end, 4))
    return rows


def multiply_gaps(rows):
    mul = [row[0] for row in rows if row[2] == "mul.s"]
    return min((r - l) // 4 for l, r in zip(mul, mul[1:]))


def audit(baseline, candidate):
    old, new = symbols(baseline), symbols(candidate)
    for name, at in EXPECTED_DATA.items():
        assert old[name] == new[name] == at, (name, old[name], new[name])
        print(f"{name}=0x{at:08x} both")
    assert old["measure"] == new["measure"] == 0x80010DA0
    at = 0x800105C0
    assert old["project_blocked"] == new["project_blocked"] == at
    prior = instructions(baseline, at, at + 0x374)
    ctrl = instructions(candidate, at, at + 0x374)
    assert [r[1] for r in prior] == [r[1] for r in ctrl]
    print(f"control=0x{at:08x} words={len(ctrl)} whole_function_exact=1")
    loop = 0x800106B8
    inner = instructions(candidate, loop, loop + 63 * 4)
    assert sum(op == "mul.s" for _, _, op, _ in inner) == 8
    assert not any("(sp)" in row[3] for row in inner)

    start, end = (new[f"v6x32_dot_{key}"] for key in ("begin", "end"))
    body = instructions(candidate, start, end)
    ops = Counter(row[2] for row in body)
    assert ops == dict(lbu=64, lwc1=96, sll=64, addu=64, **{"mul.s": 64, "add.s": 64}, nop=5)
    assert not any("(sp)" in row[3] for row in body)
    code_reads = [int(args.split(",")[1].split("(")[0]) for _, _, op, args in body if op == "lbu"]
    assert code_reads == [offset for k in range(32) for offset in (2 + k, 36 + k)]
    fp_loads = [int(args.split(",")[1].split("(")[0]) for _, _, op, args in body if op == "lwc1"]
    assert fp_loads == [offset for k in range(32) for offset in (4 * k, 0, 0)]
    assert multiply_gaps(body) >= 3
    last_mul = {}
    chain_writes = Counter()
    for pc, _, op, operands in body:
        fields = operands.split(",")
        if op == "mul.s":
            last_mul[fields[0]] = pc
            assert fields[0] == fields[2]
        if op == "add.s":
            assert (pc - last_mul[fields[2]]) // 4 >= 5
            assert fields[0] == fields[1]
            chain_writes[fields[0]] += 1
    assert len(chain_writes) == 8 and set(chain_writes.values()) == {8}
    scheduled = new["project_scheduled"]
    whole = instructions(candidate, scheduled, scheduled + 0x8B4)
    assert multiply_gaps(whole) >= 2
    print(f"candidate=0x{scheduled:08x} dot=[0x{start:08x},0x{end:08x})")
    print(f"dot_words={len(body)} counts={dict(sorted(ops.items()))} mul_start_gap={multiply_gaps(body)} "
          "mul_to_add_min=5 inner_stack_accesses=0")
    old_count, new_count = len(inner) * 8 * BAND_PAIRS, len(body) * BAND_PAIRS
    print(f"control_dot_words_per_band={old_count} candidate_dot_words_per_band={new_count} "
          f"saved_issue_slots={old_count - new_count}")


if __name__ == "__main__":
    audit(*(Path(arg) for arg in sys.argv[1:]))
