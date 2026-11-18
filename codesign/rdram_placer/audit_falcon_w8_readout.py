"""Static W8 LPV readout bounds for the bank and replay of archived host rows.

No executable, emulator or device is run. Box bounds do not measure natural
activation or overflow frequencies. Host rows are not target parity evidence.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from falcon_w8_residency import DIRECTORY_ENTRY, HEADER, inspect_bank

PREFIX = "T64BENCH,FALCON_TOKEN,"
TRACE = re.compile(PREFIX + r"n=(\d+),id=(\d+),logits_crc=([0-9a-f]{8})")
ORACLE = re.compile(r"(\d+) (\d+) ([0-9a-f]{8})")
PIN = "ecfc7e7a194890e285d998e91f613cf255030f928fbdf213db115cba9c8cb0a1"
POS_LIMIT = (1 << 23) - 1


def lpv(dot):
    return ((dot * 256 + (1 << 31)) % (1 << 32)) - (1 << 31)


def scan(data):
    inspect_bank(data, PIN)
    _, *h = HEADER.unpack_from(data)
    spans = []
    max_body = 0
    body_groups = 0
    head = None
    for i in range(h[12]):
        rows, cols, sr, n, off, size, code, real = DIRECTORY_ENTRY.unpack_from(
            data, h[11] + i * DIRECTORY_ENTRY.size)
        if not (0 < real <= rows == sr * n and cols > 0 and cols % 32 == 0
                and code == sr * cols and size == code + sr * (cols // 32) * 4
                and off % 16 == 0):
            raise ValueError("unexpected matrix geometry")
        spans.append((off, off + n * size))
        for s in range(n):
            count = max(0, min(sr, real - s * sr))
            w = np.frombuffer(data, dtype=np.int8, count=code, offset=off + s * size)
            if np.any(w == -128):
                raise ValueError("unexpected -128 in known exporter format")
            l1 = np.abs(w).reshape(cols // 32, sr, 32)[:, :count, :].sum(axis=2)
            if i == 0:
                if head is None:
                    if (real, cols) != (32768, 512):
                        raise ValueError("unexpected tied head shape")
                    head = []
                head.extend(map(int, l1.sum(axis=0)))
            elif count:
                max_body = max(max_body, int(l1.max()))
                body_groups += l1.size
    if not head or len(head) != 32768 or not max_body:
        raise ValueError("missing head or body rows")
    if any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
        raise ValueError("unordered or overlapping matrix spans")
    row = max(range(len(head)), key=head.__getitem__)
    return {
        "physical_shift": 8, "body_groups": body_groups, "max_body_group_l1": max_body,
        "head_rows": len(head), "max_head_row_l1": head[row], "max_head_l1_row": row,
        "symmetric_no_wrap_qmax_all_head_rows": POS_LIMIT // head[row],
        "contracts": [{
            "qmax": q, "worst_body_group_abs_dot": q * max_body,
            "body_box_no_wrap": q * max_body <= POS_LIMIT,
            "head_rows_with_box_wrap_witness": sum(v * q > POS_LIMIT for v in head),
            "max_l1_row_sign_aligned_dot": q * head[row],
            "max_l1_row_sign_aligned_shifted_readout": lpv(q * head[row]),
        } for q in (2047, 32767)],
    }


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def host_rows(root):
    lines = (root / "native.stderr").read_text().splitlines()
    init = [s for s in lines if s.startswith("T64BENCH,SMOL_INIT,")]
    prompt = [s for s in lines if s.startswith("T64BENCH,SMOL_PROMPT,")]
    done = [i for i, s in enumerate(lines) if s.startswith("T64BENCH,SMOL_RUN_DONE,")]
    indexed = [(i, TRACE.fullmatch(s)) for i, s in enumerate(lines) if s.startswith(PREFIX)]
    if (len(init) != 1 or len(prompt) != 1 or len(done) != 1
            or lines[done[0]] != "T64BENCH,SMOL_RUN_DONE,1"
            or not init[0].startswith("T64BENCH,SMOL_INIT,ctx=192,max_prompt=1,")
            or not prompt[0].startswith("T64BENCH,SMOL_PROMPT,index=1,tokens=1,")
            or any(not m or not lines.index(prompt[0]) < i < done[0] for i, m in indexed)):
        raise ValueError("bad host context, prompt, rows or terminal")
    rows = [(int(m[1]), int(m[2]), m[3]) for _, m in indexed]
    expected = [ORACLE.fullmatch(s) for s in (root / "expected_128.txt").read_text().splitlines()]
    if (any(m is None for m in expected) or rows != [(int(m[1]), int(m[2]), m[3]) for m in expected]
            or [r[0] for r in rows] != list(range(128)) or any(r[1] >= 32768 for r in rows)):
        raise ValueError("host oracle must exactly match 128 indexed vocab rows from terminal log")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True, help="retained private falcon-w8 result root")
    a = ap.parse_args()
    hosts = {}
    rows = []
    for folder in ("host", "host-q15"):
        root = a.root / folder
        rows.append(host_rows(root))
        hosts[folder] = {name: digest(root / name) for name in (
            "native_falcon_w8", "native.stderr", "expected_128.txt")}
    result = {
        "evidence": "STATIC_BANK_BOX_BOUNDS_AND_RETAINED_HOST_TRACE_NOT_TARGET_PARITY",
        "bank_sha256": PIN, "readout": scan((a.root / "bank/falcon-w8.bank").read_bytes()),
        "host_sha256": hosts, "host_context": 192, "prompt_index": 1, "prompt_tokens": 1,
        "host_prefix": {"rows": 32, "first_id_crc": [r[0][1:] for r in rows],
                        "id_matches": sum(a[1] == b[1] for a, b in zip(*rows) if a[0] < 32),
                        "crc_matches": sum(a[2] == b[2] for a, b in zip(*rows) if a[0] < 32)},
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
