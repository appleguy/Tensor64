#!/usr/bin/env python3
"""Guard the Q6 overlay's four-cycle RSP vector-unit dependencies."""
from __future__ import annotations

import re
from pathlib import Path


SOURCE = Path(__file__).with_name("rsp_multipos_q6.S").read_text()


def _macro(name: str) -> list[str]:
    match = re.search(
        rf"^\.macro\s+{re.escape(name)}(?:\s|$)(.*?)^\.endm\s*$",
        SOURCE,
        re.MULTILINE | re.DOTALL,
    )
    assert match, f"missing {name} macro"
    instructions = []
    for raw in match.group(1).splitlines():
        line = raw.partition("#")[0].strip()
        if not line or line.startswith(".") or line.endswith(":"):
            continue
        instructions.append(re.sub(r"\s+", " ", line))
    return instructions


def _index(instructions: list[str], expression: str) -> int:
    pattern = re.compile(expression, re.IGNORECASE)
    matches = [i for i, instruction in enumerate(instructions) if pattern.search(instruction)]
    assert len(matches) == 1, f"expected one {expression!r}, found {len(matches)}"
    return matches[0]


def _gap(instructions: list[str], producer: str, consumer: str) -> int:
    return _index(instructions, consumer) - _index(instructions, producer) - 1


def test_sum_mtc2_values_have_four_issue_slots_before_vsubc() -> None:
    instructions = _macro("compute_position")
    assert _gap(instructions, r"mtc2 t3, \$v09\.e0", r"vsubc \$v29,") >= 3


def test_scale_mtc2_values_have_four_issue_slots_before_vmudl() -> None:
    instructions = _macro("compute_position")
    assert _gap(instructions, r"mtc2 t7, \$v02\.e0", r"vmudl \$v28,") >= 3


def test_dot_vector_adds_retire_before_dmem_stores() -> None:
    instructions = _macro("dot_and_accumulate")
    assert _gap(instructions, r"vadd \$v30,", r"sqv \$v29,") >= 2


def test_output_vector_adds_retire_before_dmem_stores() -> None:
    instructions = _macro("compute_position")
    assert _gap(instructions, r"vadd \$v14,", r"sqv \$v12,") >= 2


if __name__ == "__main__":
    for test in (
        test_sum_mtc2_values_have_four_issue_slots_before_vsubc,
        test_scale_mtc2_values_have_four_issue_slots_before_vmudl,
        test_dot_vector_adds_retire_before_dmem_stores,
        test_output_vector_adds_retire_before_dmem_stores,
    ):
        test()
    print("PASS q6 RSP vector-unit dependency spacing")
