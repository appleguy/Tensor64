#!/usr/bin/env python3
"""Disassemble/binary-check exact rearrangements. Does not assert numerical proof."""
from __future__ import annotations
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MODULE = ROOT / "codesign/event_sim/rsp_pipe_ares_compare.py"
spec = importlib.util.spec_from_file_location("rsp_compare_standalone", MODULE)
assert spec and spec.loader
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)
HERE = Path(__file__).resolve().parent


def analyze(name: str):
    elf = HERE / "obj" / f"rsp_stopwatch_{name}.elf"
    base, words = compare.text_words(elf)
    loops = compare.backwards(base, words)
    # The GEMV is the inner backedge, with exactly 4 512-MAC iterations.
    targets = sorted(loops, key=lambda loop: loop[1], reverse=True)
    assert len(targets) == 2, loops
    pc, target, _ = targets[0]
    assert target % 8 == 0, (name, target)
    assert pc + 8 <= base + len(words) * 4
    return {
        "name": name,
        "sha256_elf": hashlib.sha256(elf.read_bytes()).hexdigest(),
        "imem_bytes": len(words) * 4,
        "backedge_pc": hex(pc),
        "backedge_target_pc": hex(target),
        "body_instruction_words": (pc - target) // 4 + 2,
        "instruction_words": words,
    }


def run():
    all_data = [analyze(v) for v in ("baseline", "early", "hoist", "empty")]
    baseline = all_data[0]
    reference_words = Counter(baseline["instruction_words"])
    for item in all_data:
        assert item["imem_bytes"] <= 4096
        expected_length = 3 if item["name"] == "empty" else 218
        assert item["body_instruction_words"] == expected_length
        if item["name"] == "empty":
            item["instruction_word_multiset_equals_baseline"] = False
            item["instruction_words"] = len(item["instruction_words"])
            continue
        assert item["imem_bytes"] == baseline["imem_bytes"]
        # The same instruction words must exist in all source images:
        # same opcodes/operands, only changed order, branch offsets unchanged.
        assert Counter(item["instruction_words"]) == reference_words, item["name"]
        item["instruction_word_multiset_equals_baseline"] = True
        item["instruction_words"] = len(item["instruction_words"])
    print(json.dumps({"evidence": "ASSEMBLED-HOST-NO-GUEST-PROOF",
                      "variants": all_data}, indent=2))


if __name__ == "__main__":
    run()
