"""Use the actual current C read planner for bank-pinned W8 matrix traffic."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import tempfile

from .falcon_w8_prefill import PROMPT_BYTES
from .falcon_w8_source_tick import BANK_SHA, SECTOR, entries

ROOT = Path(__file__).resolve().parents[2]
HEADER = ROOT / "benchmarks/n64/falcon_sd_read_plan.h"
PROGRAM = ROOT / "benchmarks/n64/falcon_w8/inspect_read_plan.c"


def ranges(bank, tensors):
    head = tensors[0]
    prompt_start = struct.unpack_from(">I", bank, 72)[0] + PROMPT_BYTES
    n = struct.unpack_from(">I", bank, prompt_start + 48)[0]
    if n != 14:
        raise ValueError("expected all 14 W8 baseline prompt IDs")
    ids = struct.unpack_from(f">{n}I", bank, prompt_start + 52)
    if any(not 0 <= token < head.rows for token in ids):
        raise ValueError("prompt ID outside W8 vocabulary")

    def embedding(token):
        return head.offset + (token // head.slab_rows) * head.slab_bytes, head.slab_bytes

    all_matrices = [(t.offset + i * t.slab_bytes, t.slab_bytes)
                    for t in tensors for i in range(t.count)]
    # Aggregates only: actual guest orders body before head.
    return all_matrices, [embedding(token) for token in ids], embedding


def evaluate(program, request_sizes):
    args = "".join(f"{offset} {size} 0 {raw:d}\n" for offset, size, raw in request_sizes)
    result = subprocess.run([str(program)], input=args, text=True, capture_output=True, check=True)
    counts = []
    for (_, size, raw), line in zip(request_sizes, result.stdout.splitlines(), strict=True):
        calls, sectors, direct, bounce = map(int, line.split())
        if (direct + bounce != size or sectors * SECTOR < size or not 0 < calls <= sectors
                or (not raw and direct) or direct % SECTOR):
            raise ValueError("host C planner returned inconsistent traffic")
        counts.append(Counter(payload_bytes=size, request_bytes=sectors * SECTOR, requests=calls,
                              direct_payload_bytes=direct, bounce_payload_bytes=bounce))
    total = Counter()
    for row in counts:
        total.update(row)
    return dict(total)


def audit(bank, testfs_receipt):
    tensors = entries(bank)
    mats, prompt_rows, embed = ranges(bank, tensors)
    # Even though the embedding LBA changes, check every slab representative.
    # Both prefill and steady matrix destinations are 16-byte-aligned staging.
    with tempfile.TemporaryDirectory(prefix="falcon-w8-plan-") as work:
        exe = Path(work) / "planner"
        subprocess.run(["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                        str(PROGRAM), "-o", str(exe)], check=True)
        modes = {}
        for name, direct in (("testfs", False), ("raw_sd", True)):
            def count(rs):
                return evaluate(exe, [(p, n, direct) for p, n in rs])
            vectors = [count([embed(i * tensors[0].slab_rows)]) for i in range(tensors[0].count)]
            if any(v != vectors[0] for v in vectors):
                raise ValueError("embedding slab changes aggregate request geometry")
            modes[name] = dict(prefill=count(prompt_rows + mats),
                               steady=count([embed(0)] + mats),
                               embedding_slabs=len(vectors))
    if testfs_receipt["bank_sha256"] != BANK_SHA or testfs_receipt["matched_rows"] != 6:
        raise ValueError("wrong retained TestFS comparison")
    seen = Counter()
    for row in testfs_receipt["rows"]:
        stage = "prefill" if row["scope"] == "prefill" else "steady"
        want = modes["testfs"][stage]
        if (want["payload_bytes"], want["request_bytes"]) != (
                row["payload_bytes"], row["testfs_sector_read_bytes"]):
            raise ValueError("C planner disagrees with the retained TestFS byte counters")
        seen[stage] += 1
    if seen != {"prefill": 1, "steady": 5}:
        raise ValueError("wrong TestFS scope")
    return dict(scope="current host C planner, bank-derived requests; no device I/O, retries, or timing",
                logical_scope="14-ID prefill and single-token compute, excluding startup and token-piece reads",
                bank_sha256=BANK_SHA, read_plan_sha256=hashlib.sha256(HEADER.read_bytes()).hexdigest(),
                driver_sha256=hashlib.sha256(PROGRAM.read_bytes()).hexdigest(),
                testfs_emulated_byte_rows_checked=sum(seen.values()),
                note="TestFS bytes cross-check the model, not raw SD or command count on hardware",
                **modes)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bank", type=Path)
    p.add_argument("--testfs-receipt", type=Path, default=Path(__file__).with_name("falcon_w8_testfs_traffic_receipt.json"))
    a = p.parse_args()
    print(json.dumps(audit(a.bank.read_bytes(), json.loads(a.testfs_receipt.read_text())),
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
