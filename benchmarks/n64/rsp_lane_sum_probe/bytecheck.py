#!/usr/bin/env python3
"""Binary checks of the assembled lane-sum ucodes: IMEM bytes, loop structure, and that sig = merged + exactly the predicted
vaddc words. Does not execute anything and is not a numerical proof (Ares/console samples and test_sigref.py are)."""
from __future__ import annotations
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("rsp_compare_standalone", ROOT / "codesign/event_sim/rsp_pipe_ares_compare.py")
assert spec and spec.loader
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)
HERE = Path(__file__).resolve().parent
IMEM_BYTES = 4096


def section_sizes(elf: Path) -> dict:
    b = elf.read_bytes()
    shoff = struct.unpack_from(">I", b, 0x20)[0]
    shents, shn, namesidx = struct.unpack_from(">HHH", b, 0x2e)
    secs = [struct.unpack_from(">10I", b, shoff + shents * i) for i in range(shn)]
    ns = secs[namesidx]
    names = b[ns[4]: ns[4] + ns[5]]
    return {names[s[0]:].split(b"\0")[0].decode(): s[5] for s in secs if s[5]}


def is_vaddc(word: int) -> bool:
    """COP2 (opcode 0x12) with the CO bit and function field VADDC (0x14)."""
    return (word >> 26) == 0x12 and (word >> 25) & 1 and (word & 0x3F) == 0x14


def analyze(name: str) -> dict:
    elf = HERE / "obj" / f"rsp_lsum_{name}.elf"
    base, words = compare.text_words(elf)
    out = {"name": name, "sha256_elf": hashlib.sha256(elf.read_bytes()).hexdigest(), "imem_text_bytes": len(words) * 4,
           "sections": section_sizes(elf), "instruction_words": words}
    if name in ("baseline", "merged", "sig", "empty"):
        loops = compare.backwards(base, words)
        targets = sorted(loops, key=lambda loop: loop[1], reverse=True)
        assert len(targets) == 2, loops
        pc, target, _ = targets[0]
        assert target % 8 == 0, (name, target)
        out.update(backedge_pc=hex(pc), backedge_target_pc=hex(target), body_instruction_words=(pc - target) // 4 + 2)
    return out


def run():
    harness = {n: analyze(n) for n in ("baseline", "merged", "sig", "empty")}
    overlay = {n: analyze(n) for n in ("prod", "prodsig")}
    for n, item in harness.items():
        assert item["imem_text_bytes"] <= IMEM_BYTES
        assert item["body_instruction_words"] == (3 if n == "empty" else 234 if n == "sig" else 218), n
    assert harness["merged"]["imem_text_bytes"] == harness["baseline"]["imem_text_bytes"]
    # sig = merged body + exactly 16 vaddc words (4 per macro copy) and a 4-instruction signature store after the loop
    assert harness["sig"]["imem_text_bytes"] == harness["merged"]["imem_text_bytes"] + 16 * 4 + 4 * 4
    n_vaddc = {n: sum(1 for w in harness[n]["instruction_words"] if is_vaddc(w)) for n in ("baseline", "merged", "sig")}
    vaddc_extra = n_vaddc["sig"] - n_vaddc["merged"]
    assert vaddc_extra == 16 and n_vaddc["baseline"] == n_vaddc["merged"], n_vaddc   # production already has its own vaddc
    extra = Counter(harness["sig"]["instruction_words"]) - Counter(harness["merged"]["instruction_words"])
    assert sum(c for w, c in extra.items() if is_vaddc(w)) == vaddc_extra
    prod, prodsig = overlay["prod"]["imem_text_bytes"], overlay["prodsig"]["imem_text_bytes"]
    assert prodsig <= IMEM_BYTES
    summary = {
        "evidence": "ASSEMBLED-HOST-NO-GUEST-PROOF",
        "harness_text_bytes": {n: v["imem_text_bytes"] for n, v in harness.items()},
        "harness_body_words": {n: v["body_instruction_words"] for n, v in harness.items()},
        "vaddc_words": n_vaddc,
        "extra_vaddc_words_in_sig_vs_merged": vaddc_extra,
        "overlay_text_bytes": {"production": prod, "lane_sum_variant": prodsig, "delta": prodsig - prod,
                               "delta_vaddc_only_expected": 64, "delta_signature_store_tail": prodsig - prod - 64,
                               "imem_limit": IMEM_BYTES, "margin_after": IMEM_BYTES - prodsig},
        "overlay_sections": {n: v["sections"] for n, v in overlay.items()},
        "sha256_elf": {n: v["sha256_elf"] for n, v in {**harness, **overlay}.items()},
    }
    print(json.dumps(summary, indent=2))
    (HERE / "bytecheck.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    run()
