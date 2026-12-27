"""Check the physical slot policy and score the original payload on the host."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ORACLE = None
LAYOUT = None


def expected(path):
    text = path.read_text()
    rows = re.findall(r"^T 0 (\d+) (\d+) ([0-9a-f]{8})", text, re.MULTILINE)
    if [int(r[0]) for r in rows] != list(range(64)):
        raise ValueError(f"{path.name} is missing a position")
    return rows


def compile_host(code, output, *flags):
    subprocess.run(["cc", "-std=gnu17", "-O2", "-ffp-contract=off", "-fno-fast-math", *flags,
                    "-I", str(SOURCE), "-x", "c", "-", "-lm", "-o", output],
                   input=code.encode(), check=True)


def check_layout():
    # Exact declarations/functions from the pinned placement revision.
    rows = source("n1_rsp.h").splitlines()
    layout = "\n".join(rows[100:102]+rows[271:306]+rows[373:381])
    body = change(LAYOUT, "/* HISTORICAL_LAYOUT */", layout)
    body = change(body, "/* HISTORICAL_MAP */", rows[608])
    compile_host(body, "test_slots", "-fsanitize=address,undefined", "-fno-sanitize-recover=all")
    with Path("layout.log").open("w") as out:
        subprocess.run(["./test_slots"], stdout=out, check=True)
    lines = Path("layout.log").read_text().splitlines()
    if lines[-1] != "LAYOUT,arms=4,positions=128,packets=1028,errors=0":
        raise ValueError("incomplete layout test")
    mapping = {}
    for i, arm in enumerate(ARMS):
        if f"arm={arm},allocated=62,eligible={int(arm[1:])}," not in lines[i * 5]:
            raise ValueError("wrong arm metadata")
        counts = []
        for j, n in enumerate((24, 21, 17, 14)):
            active = int(arm[1:]) + n
            label = f"SLOT_MAP,pos={16*j},active={active},borrowed={n},"
            if not lines[i * 5 + 1 + j].startswith(label):
                raise ValueError("wrong active or borrowed count")
            counts.append(active)
        mapping[arm] = counts
    return mapping


def check_link():
    text = Path("linked.list").read_text()
    main = text.split("<main>:", 1)[1].split("file format", 1)[0]
    edges = re.findall(r"^([0-9a-f]+):[^\n]*mfc0\s+\w+,c0_count", main, re.M)
    if len(edges) != 2:
        raise ValueError("expected two Count reads in main")
    bracket = main[main.index(edges[0]+":"):main.index(edges[1]+":")]
    if re.findall(r"jal\s+\w+ <([^>]+)>", bracket) != ["n1_step.constprop.0", "pi_disarm"]:
        raise ValueError("whole-step timing bracket changed")
    for marker in ("<__wrap_usb_write>", "<usb_sc64_write>:", "<sc64aux_init>",
                   "<__wrap_surface_alloc>:", "<slots_for>:", "<ld_irq>:", "<ld_step>:"):
        if marker not in text:
            raise ValueError(f"missing {marker}")
    return edges


def check():
    os.chdir(BUILD)
    os.environ["TMPDIR"] = str(BUILD)
    meta = json.loads(Path("composition.json").read_text())
    packed = SOURCE / "token-rom.z64"
    verify_payload(packed)
    body = Path(meta["program"]).read_bytes()
    if len(body) != meta["program_bytes"] or zhash(body) != meta["program_zhash"]:
        raise ValueError("program does not match pinned bytes")
    if any(logical_hash(body, a, packed) != meta["assembled_zhash"][a] for a in ARMS):
        raise ValueError("logical image mismatch")
    for f, digest in meta["inputs_zhash"].items():
        if zhash(Path(f)) != digest:
            raise RuntimeError("changed build input: "+f)
    mapping = check_layout()
    edges = check_link()
    h = (SOURCE / "n1.h").read_text()
    h = change(h, "n1_gold(o, t, rows, cols, q, 0)", "n1_gold(o, t, rows, cols, q, 1)")
    compile_host(change(ORACLE, '#include "n1.h"', h), "n1_oracle")
    with Path("oracle.log").open("w") as out:
        subprocess.run(["./n1_oracle", packed], stdout=out, check=True)
    observed = expected(Path("oracle.log"))
    arms = ["2-P", "3-W", "4-W", "5-P"]
    for arm in arms:
        prior = expected(SOURCE / "physical-placement-20261225" / arm / "guest_usb.log")
        if prior != observed:
            i = next(i for i in range(64) if prior[i] != observed[i])
            raise RuntimeError(f"{arm} position {i}: observed {observed[i]} expected {prior[i]}")
    footer = Path("oracle.log").read_text().splitlines()[-1]
    if footer != "ORACLE,rows=493,remaps=43":
        raise ValueError("unexpected row or shadow count")
    print(json.dumps(dict(source_revision=REV, program=meta["program_zhash"],
                          program_bytes=len(body), logical_images=meta["assembled_zhash"],
                          recorded_arms=arms, positions=len(observed),
                          exact_id_crc_pairs=len(observed)*len(arms), last=observed[-1],
                          slot_counts=mapping, slot_history_positions=128, usb_sizes=1028,
                          linked_count_edges=edges, engram_rows=493, shadow_reads=43,
                          historical_log_zhash={arm: zhash(SOURCE / "physical-placement-20261225" /
                                                          arm / "guest_usb.log") for arm in arms},
                          oracle_zhash=zhash(Path("oracle.log")),
                          host_only=True), indent=2))


if __name__ == "__main__":
    if ORACLE is None:
        if sys.argv[1:] != ["--pipe"]:
            raise SystemExit("Render with --pipe and execute on the build host.")
        here = Path(__file__)
        shared = here.with_name("build.py").read_text().split("def main():", 1)[0]
        print(shared)
        layout = here.with_name("test_slots.c").read_text().replace(
            '#include "slots.h"', here.with_name("slots.h").read_text())
        insert = "ORACLE = " + repr(here.with_name("oracle.c").read_text()) + "\nLAYOUT = " + repr(layout)
        print(here.read_text().replace("ORACLE = None\nLAYOUT = None", insert, 1))
    else:
        check()
