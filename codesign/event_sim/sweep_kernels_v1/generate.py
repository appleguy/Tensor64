"""Deterministic 200-row G3-A kernel/layout candidate generator.

The inner ScaledGemv_Batch schedule is pinned to the verified T-23 w1 winner.
This generator changes only outer tiling/batching, PI chunking and overlap,
RDRAM layout hypotheses, and output-buffer handling.
"""
from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
SHAPE_PATH = HERE / "shape_spec.json"
COUNT = 200
START = 2107
STEP = 997

AXES = {
    "context_tokens": (128, 256),
    "rsp_tiles_per_task": (1, 2, 4, 8),
    "pi_chunk_bytes": (4096, 16384, 65536, 262144, 1048576),
    "prefetch_depth": (1, 2, 3, 4),
    "overlap_policy": ("serial", "overlap"),
    "region_order": (
        "source_order",
        "staging_before_kv",
        "head_before_kv",
        "kv_last",
    ),
    "alignment_bytes": (16, 64, 128, 256),
    "bank_policy": (
        "contiguous_hypothesis",
        "interleave2_hypothesis",
        "interleave4_hypothesis",
    ),
    "output_buffer_mode": (
        "single",
        "double_logits",
        "double_q6",
        "double_logits_and_q6",
    ),
    "pi_rate_profile": ("control_long_dma", "fast_long_dma"),
}

INPUT_FILES = (
    "codesign/event_sim/accuracy_card_v1/card.json",
    "codesign/event_sim/shape_generator.py",
    "codesign/event_sim/sweep_capacity.py",
    "codesign/event_sim/rsp_pipe_rank.py",
    "codesign/event_sim/resource_dag.py",
    "codesign/event_sim/arm_pricing_v1.py",
    "codesign/event_sim/freeze_shape.py",
    "codesign/event_sim/RESULT.md",
    "codesign/event_sim/sweep_models_v1/generate.go",
    "codesign/event_sim/sweep_models_v1/fit_checks.jsonl",
    "codesign/rsp_superopt/search/frontier.md",
    "codesign/rsp_superopt/search/spotcheck.json",
    "codesign/rsp_superopt/search/winners/w1.json",
    "tools/t64calc/main.go",
    "tools/t64calc/layout.go",
    "codesign/event_sim/sweep_kernels_v1/shape_spec.json",
    "codesign/event_sim/sweep_kernels_v1/generate.py",
    "codesign/event_sim/sweep_kernels_v1/run_sweep.py",
)

PI_RATES = {"control_long_dma": 14_760_000, "fast_long_dma": 19_460_000}
TICK_HZ = 46_875_000
RSP_HZ = 62_500_000
RSP_CYCLES_PER_TILE = 803
TILE_MACS = 2048


def zhash(files: list[Path]) -> dict[str, str]:
    exe = shutil.which("zhash") or "/Users/tech/.local/bin/zhash"
    proc = subprocess.run(
        [exe, "-j", "8", *[str(path) for path in files]],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    result: dict[str, str] = {}
    for line in proc.stdout.splitlines():
        digest, path_text = line.split("  ", 1)
        path = Path(path_text).resolve()
        try:
            rel = path.relative_to(ROOT).as_posix()
        except ValueError:
            rel = path.as_posix()
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"invalid zhash receipt for {rel}")
        result[rel] = digest
    expected = set()
    for path in files:
        resolved = path.resolve()
        try:
            key = resolved.relative_to(ROOT).as_posix()
        except ValueError:
            key = resolved.as_posix()
        expected.add(key)
    if set(result) != expected:
        raise ValueError("zhash returned an incomplete or unexpected file set")
    return dict(sorted(result.items()))


def input_hashes() -> dict[str, str]:
    files = [ROOT / name for name in INPUT_FILES]
    missing = [path.as_posix() for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing generator input(s): " + ", ".join(missing))
    return zhash(files)


def load_references() -> dict:
    shape = json.loads(SHAPE_PATH.read_text(encoding="utf-8"))
    if shape.get("schema") != "tensor64.g3-kernel-sweep-shape.v1":
        raise ValueError("unexpected G3 sweep shape schema")

    winner_path = ROOT / "codesign/rsp_superopt/search/winners/w1.json"
    winner = json.loads(winner_path.read_text(encoding="utf-8"))
    spotcheck = json.loads(
        (ROOT / "codesign/rsp_superopt/search/spotcheck.json").read_text(encoding="utf-8")
    )
    if not (winner.get("winner") == "w1" and winner.get("verified") is True):
        raise ValueError("T-23 w1 is not marked verified")
    if winner.get("ares", {}).get("cycles") != RSP_CYCLES_PER_TILE:
        raise ValueError("T-23 w1 cycle receipt changed")
    if spotcheck.get("handoff", {}).get("schedule") != "winners/w1.json":
        raise ValueError("T-23 consumer handoff no longer names w1")
    report = (ROOT / "codesign/rsp_superopt/search/frontier.md").read_text(encoding="utf-8")
    pipe_rank = (ROOT / "codesign/event_sim/rsp_pipe_rank.py").read_text(encoding="utf-8")
    if "32-row × 64-column, 2,048-MAC tiles" not in report:
        raise ValueError("T-23 report no longer confirms the 32x64 tile")
    if "2048 MAC" not in pipe_rank:
        raise ValueError("rsp_pipe_rank tile size changed")

    accuracy = json.loads(
        (ROOT / "codesign/event_sim/accuracy_card_v1/card.json").read_text(encoding="utf-8")
    )
    families = {row["family"]: row for row in accuracy["families"]}
    if families["rsp_gemv_i4"].get("evidence_class") != "uncalibrated":
        raise ValueError("accuracy card changed; re-review before scoring")
    if families["engram_read"].get("evidence_class") != "uncalibrated":
        raise ValueError("accuracy card changed; re-review before scoring")

    anchor_path = ROOT / "codesign/event_sim/sweep_models_v1/fit_checks.jsonl"
    anchor = None
    with anchor_path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("row_id") == "G3-A":
                anchor = row
                break
    if anchor is None:
        raise ValueError("G3-A ledger anchor not found")
    allocations = anchor["allocations"]
    if sum(row["bytes"] for row in allocations) != anchor["t64calc_ledger_receipt"]["total"]:
        raise ValueError("G3-A source ledger receipt does not match its allocations")
    if any(row.get("class") != "ANALYTIC" for row in allocations):
        raise ValueError("G3-A capacity anchor contains a non-ANALYTIC allocation")

    return {
        "shape": shape,
        "winner": winner,
        "spotcheck": spotcheck,
        "accuracy": accuracy,
        "families": families,
        "anchor": anchor,
    }


def variants() -> list[dict]:
    names = list(AXES)
    values = [AXES[name] for name in names]
    total = math.prod(len(row) for row in values)
    if math.gcd(STEP, total) != 1:
        raise ValueError("variant index stride must be coprime to the Cartesian space")
    result = []
    for index in range(COUNT):
        mixed = (START + index * STEP) % total
        selected = {}
        for name, choices in reversed(list(zip(names, values))):
            selected[name] = choices[mixed % len(choices)]
            mixed //= len(choices)
        result.append({"variant_id": f"K{index + 1:03d}", **selected})
    return result


def rate_bytes_per_second(profile: str) -> int:
    return PI_RATES[profile]
