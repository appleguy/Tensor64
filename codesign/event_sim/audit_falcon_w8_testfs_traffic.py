"""Audit guest transport counters in the accepted Falcon TestFS capture, offline."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from scripts.audit_falcon_w8_testfs import compare
from .falcon_w8_prefill import model
from .falcon_w8_source_tick import BANK_SHA, entries, lower

PROFILE = re.compile(
    r"T64BENCH,SMOL_(PREFILL|STEP),n=(\d+),total_ticks=(\d+),dma_ticks=(\d+),"
    r"rsp_ticks=(\d+),epilogue_ticks=\d+,quant_ticks=\d+,attn_ticks=\d+,"
    r"norm_act_ticks=\d+,rom_bytes=(\d+),heap_used=\d+")
TRANSPORT = re.compile(r"T64BENCH,SD_PI_RAW,n=(\d+),bytes=(\d+),raw_ticks=(\d+),raw_ms=\d+")
PREFILL_HEAD = re.compile(r"T64BENCH,SMOL_PREFILL_HEAD,head_ticks=(\d+)")
STEP_SPLIT = re.compile(r"T64BENCH,SMOL_STEP_SPLIT,n=(\d+),fwd=(\d+),head=(\d+)")
STEP_INDICES = (1, 2, 10, 20, 30)


def rows(lines):
    """Join exactly the source-emitted profile/transport/split triples."""
    prefixes = ("T64BENCH,SMOL_PREFILL,", "T64BENCH,SMOL_STEP,",
                "T64BENCH,SD_PI_RAW,", "T64BENCH,SMOL_PREFILL_HEAD,",
                "T64BENCH,SMOL_STEP_SPLIT,")
    found = [(i, row) for i, row in enumerate(lines) if row.startswith(prefixes)]
    expected = [("PREFILL", 14)] + [("STEP", n) for n in STEP_INDICES]
    if len(found) != 3 * len(expected):
        raise ValueError("missing or duplicate Falcon profile rows")
    out = []
    for k, (scope, want_n) in enumerate(expected):
        (i, profile), (j, transport), (h, split) = found[k * 3:k * 3 + 3]
        a, b = PROFILE.fullmatch(profile), TRANSPORT.fullmatch(transport)
        c = (PREFILL_HEAD if scope == "PREFILL" else STEP_SPLIT).fullmatch(split)
        if not a or not b or not c or (j, h) != (i + 1, i + 2):
            raise ValueError("malformed or nonadjacent Falcon profile triple")
        kind = a[1]
        n, total, wrapper, rsp, payload = map(int, a.groups()[1:])
        tn, sector_bytes, inner = map(int, b.groups())
        if scope == "PREFILL":
            head = int(c[1])
            fwd = total - head
        else:
            sn, fwd, head = map(int, c.groups())
            if sn != want_n:
                raise ValueError("split counter index differs from sampled step")
        if (kind != scope or n != want_n or tn != want_n or rsp != 0
                or not 0 < inner <= wrapper <= total or not 0 < head < total
                or fwd + head != total or not 0 < payload <= sector_bytes
                or sector_bytes % 512):
            raise ValueError("Falcon profile scope, byte geometry, or nested counts disagree")
        out.append(dict(scope=scope.lower(), n=n, payload_bytes=payload,
                        testfs_sector_read_bytes=sector_bytes, guest_total_ticks=total,
                        guest_forward_ticks=fwd, guest_head_ticks=head,
                        guest_bank_wrapper_ticks=wrapper, guest_dfs_read_bracket_ticks=inner))
    return out


def audit(bank, sram, oracle, receipt):
    hashes = {name: hashlib.sha256(data).hexdigest()
              for name, data in (("capture.sram", sram), ("expected_32.txt", oracle))}
    if (receipt["schema"] != "tensor64.falcon.w8.ares-full-prompt.v1"
            or any(receipt["sha256"][k] != v for k, v in hashes.items())
            or receipt["bank_sha256"] != BANK_SHA):
        raise ValueError("capture or oracle does not match accepted full-prompt receipt")
    parity = compare(sram, oracle, context=64, max_prompt=19, prompt_index=1, prompt_tokens=14)
    if parity["first_divergence"]:
        raise ValueError("full-prompt TestFS parity not established")
    size = int.from_bytes(sram[8:12], "big")
    observed = rows(sram[16:16 + size].decode("utf-8").split("\n"))
    prefill = next(row["prefill_before_token_piece"] for row in model(bank)["prompt_rows"]
                   if (row["prompt_index"], row["prompt_tokens"]) == (1, 14))
    want = lower(entries(bank), 0)["total"]
    for row, prediction in zip(observed, [prefill] + [want] * len(STEP_INDICES), strict=True):
        if (row["payload_bytes"], row["testfs_sector_read_bytes"]) != (
                prediction["payload_bytes"], prediction["sector_bytes"]):
            raise ValueError("captured payload or sector-rounded read count disagrees with static model")
    return {"scope": "accepted Ares TestFS only; no physical SD, PI, or CPU throughput measurement",
            "timing": "guest CP0 brackets, nested not additive; not Ares host wall time",
            "raw_named_marker": "SD_PI_RAW is a DFS seek/read bracket in TestFS, not raw SD",
            "boundaries": "prefill and sampled steady compute include matrix/embedding reads, exclude token-piece read, UI and startup",
            "bank_sha256": BANK_SHA, "capture_sha256": hashes,
            "accepted_testfs_rom_sha256": receipt["sha256"]["candidate.z64"],
            "matched_rows": len(observed), "rows": observed}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("bank", "sram", "oracle", "receipt"):
        ap.add_argument(name, type=Path)
    args = ap.parse_args()
    out = audit(args.bank.read_bytes(), args.sram.read_bytes(), args.oracle.read_bytes(),
                json.loads(args.receipt.read_text()))
    print(json.dumps(out, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
