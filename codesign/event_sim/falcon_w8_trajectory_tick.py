"""Lower the 32-row W8 C-oracle trajectory to unpriced raw-SD Tick requests."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

from scripts.audit_falcon_w8_raw_tapes import RUNTIME_ORACLE, RUNTIME_ROM, CADENCE_ROM
from .audit_falcon_w8_read_plan import HEADER, PROGRAM, evaluate, ranges
from .falcon_w8_source_tick import BANK_SHA, VOCAB, entries


def token_rows(raw):
    if hashlib.sha256(raw).hexdigest() != RUNTIME_ORACLE:
        raise ValueError("wrong W8 C-oracle trajectory")
    rows = [line.split() for line in raw.decode("ascii").splitlines()]
    if (len(rows) != 32 or any(int(r[0]) != i or not 0 <= int(r[1]) < VOCAB
                              or len(r[2]) != 8 for i, r in enumerate(rows))):
        raise ValueError("invalid oracle rows")
    return [(int(tok), crc) for _, tok, crc in rows]


def display_ranges(bank, token):
    if not 0 <= token < VOCAB:
        raise ValueError("display token outside vocab")
    table, size = struct.unpack_from(">2I", bank, 64)
    offsets = table + 8
    pool = offsets + 4 * (VOCAB + 1)
    count, pool_bytes = struct.unpack_from(">2I", bank, table)
    if count != VOCAB or pool + pool_bytes != table + size:
        raise ValueError("unexpected tokenizer extent")
    off = offsets + token * 4
    left, right = struct.unpack_from(">2I", bank, off)
    if not 0 <= left <= right <= pool_bytes:
        raise ValueError("invalid token piece")
    n = right - left
    result = [(off, 8, True)]
    if 0 < n <= 48:
        # sd_token_bytes rounds the fetch *length*, not the pool address.
        # Padding can cross the logical piece pool end, but not the bank.
        result.append((pool + left, (n + 15) & ~15, True))
    return n, result


def audit(bank, oracle, text_receipt):
    tokens = token_rows(oracle)
    tensors = entries(bank)
    matrices, prompt_embeds, embed = ranges(bank, tensors)
    with TemporaryDirectory() as temp:
        exe = Path(temp) / "planner"
        subprocess.run(["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                        str(PROGRAM), "-o", str(exe)], check=True)

        def price(rs):
            return evaluate(exe, [(off, n, True) for off, n in rs])

        mats = Counter(price(matrices))
        prefill = dict(mats + Counter(price(prompt_embeds)))
        rows, observed = [], Counter()
        for i, (token, crc) in enumerate(tokens):
            predecessor = tokens[i-1][0] if i else None
            embedding = embed(predecessor) if i else None
            compute = dict(mats + Counter(price([embedding]))) if i else prefill
            n, requests = display_ranges(bank, token)
            display = evaluate(exe, requests)
            observed.update({"displayed": int(0 < n <= 48), "empty": int(n == 0), "too_long": int(n > 48)})
            rows.append(dict(index=i, token=token, logits_crc=crc, embedding_input=predecessor,
                             embedding_bank_offset=embedding[0] if i else None,
                             compute=compute, display=display,
                             display_source_piece_bytes=n, nominal_total=dict(Counter(compute) + Counter(display)),
                             physical_ms=None))
    useful_piece_bytes = sum(r["display_source_piece_bytes"] for r in rows
                             if 0 < r["display_source_piece_bytes"] <= 48)
    if (text_receipt["bank_sha256"] != BANK_SHA
            or text_receipt["sha256"]["expected_32.txt"] != RUNTIME_ORACLE
            or text_receipt["checked_pieces"] != len(rows)
            or text_receipt["emitted_bytes"] != useful_piece_bytes):
        raise ValueError("display byte total disagrees with retained TestFS text receipt")
    total = {}
    for k in ("compute", "display", "nominal_total"):
        counts = Counter()
        for row in rows:
            counts.update(row[k])
        total[k] = dict(counts)
    return dict(bank_sha256=BANK_SHA, c_oracle_sha256=RUNTIME_ORACLE,
                candidate_rom_identities=[RUNTIME_ROM, CADENCE_ROM],
                planner_header_sha256=hashlib.sha256(HEADER.read_bytes()).hexdigest(),
                scope="14-ID prefill then 31 decode windows through 32 display lookups; excludes init, "
                      "cart prompt PI, UI, physical service time and retries; oracle is not a raw execution",
                out_of_scope_for_timing=["SD/PI overlap and arbitration", "CPU/display/status and logging",
                                         "raw command/transfer completion timing", "independent wall time"],
                speed_gate_verified=False, testfs_display_bytes_crosscheck=useful_piece_bytes, display_piece_outcomes=dict(observed), totals=total, rows=rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("bank", type=Path)
    cli.add_argument("oracle", type=Path)
    cli.add_argument("--testfs-text", type=Path,
                     default=PROGRAM.parent / "ares-full-prompt-text.json")
    a = cli.parse_args()
    print(json.dumps(audit(a.bank.read_bytes(), a.oracle.read_bytes(),
                           json.loads(a.testfs_text.read_text())), indent=2, sort_keys=True))
