#!/usr/bin/env python3
"""Challenge the production P1 proof with rehashed full-map and policy forgeries.

This is a read-only review harness. It reads only the pinned tokenizer files,
the existing production P1 pair, and a synthetic fixture. It writes test copies
and proof outputs beneath a caller-supplied, create-only scratch directory.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

REPO = Path("/Volumes/NVM/AI_Coding_Projects/Tensor64")
CODE = REPO / "experiments/teacher_transfer_v1"
SOURCE = Path(
    "/Volumes/NVM/Tensor64-Private/working/training_panel/"
    "distillation_tokenizer_20261022/teacher_landscape_20261023/"
    "tokenizer_design_v1/t64_qwen_mix_16384.tokenizer.json"
)
TEACHER = Path(
    "/Volumes/NVM/Tensor64-Private/working/training_panel/"
    "distillation_tokenizer_20261022/teacher_landscape_20261023/downloads/"
    "nemotron-3.5-lightning-30B-A3B-Base/tokenizer.json"
)
TARGET = Path(
    "/Volumes/NVM/Tensor64-Private/working/training_panel/"
    "lightning16k_tokenizer_stage1_v1/train_only_clean_04/global_mass.tokenizer.json"
)
PAIR = Path("/Volumes/NVM/AI_Agent_Runtime/tmp/t64-sco59-globalmass-proof-20261029/p1-map")
ARRAY = PAIR / "lightning_to_globalmass_clean04.P1_projection.npy"
META = PAIR / "lightning_to_globalmass_clean04.P1_meta.json"
FIXTURE = Path("/Volumes/NVM/AI_Agent_Runtime/tmp/sco65-review-2u0b2x_v/synthetic.jsonl")
EXPECTED_ARRAY_SHA256 = "b9df9a9f9af13db3e1a1f2092fc90286b0976bad05aae0fe7c29d3747bf7342e"

sys.path.insert(0, str(CODE))
import lightning_target_compat_proof_v1 as proof  # noqa: E402


def npy_bytes(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    return buffer.getvalue()


def write_pair(root: Path, name: str, array: np.ndarray, metadata: dict) -> tuple[Path, Path]:
    array_path = root / f"{name}.P1_projection.npy"
    metadata_path = root / f"{name}.P1_meta.json"
    buffer = npy_bytes(array)
    metadata = dict(metadata)
    metadata["projection_sha256"] = hashlib.sha256(buffer).hexdigest()
    array_path.write_bytes(buffer)
    metadata_path.write_text(json.dumps(metadata, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return array_path, metadata_path


def prove_case(root: Path, name: str, array_path: Path, metadata_path: Path) -> tuple[bool, str]:
    try:
        proof.prove(SOURCE, TEACHER, TARGET, array_path, metadata_path, FIXTURE,
                    "synthetic", root / f"proof-{name}")
    except ValueError as exc:
        return False, str(exc)
    return True, "accepted"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True, help="new scratch directory; must not exist")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)

    array = np.load(ARRAY, allow_pickle=False)
    metadata = json.loads(META.read_text(encoding="utf-8"))
    actual_sha = hashlib.sha256(ARRAY.read_bytes()).hexdigest()
    assert actual_sha == EXPECTED_ARRAY_SHA256 == metadata["projection_sha256"]

    # Full original proof: recomputes the entire P1 array from pinned tokenizer bytes.
    original_accepted, original_message = prove_case(out, "original", ARRAY, META)
    assert original_accepted, original_message

    # One-row ordinary-token forgery with row counts and digest made self-consistent.
    forged = array.copy()
    assert int(forged[1000]) == 2 and int(forged[1000]) != 3
    forged[1000] = 3
    assert np.count_nonzero(forged >= 0) == np.count_nonzero(array >= 0)
    forged_array, forged_meta = write_pair(out, "ordinary-row-forgery", forged, metadata)
    accepted, ordinary_message = prove_case(out, "ordinary-row-forgery", forged_array, forged_meta)
    assert not accepted and "full P1 map rebuilt from pinned tokenizer bytes" in ordinary_message

    # Swap two mapped ordinary rows; preserve both the histogram and mapped-row count.
    teacher = Tokenizer.from_file(str(TEACHER))
    added_ids = {int(token_id) for token_id in teacher.get_added_tokens_decoder()}
    ordinary_rows = [int(row) for row in np.flatnonzero(array >= 0) if int(row) not in added_ids]
    left = ordinary_rows[0]
    right = next(row for row in ordinary_rows[1:] if array[row] != array[left])
    swapped = array.copy()
    swapped[left], swapped[right] = swapped[right], swapped[left]
    assert np.array_equal(np.sort(swapped), np.sort(array))
    assert np.count_nonzero(swapped >= 0) == np.count_nonzero(array >= 0)
    swapped_array, swapped_meta = write_pair(out, "count-preserving-row-swap", swapped, metadata)
    accepted, swap_message = prove_case(out, "count-preserving-row-swap", swapped_array, swapped_meta)
    assert not accepted and "full P1 map rebuilt from pinned tokenizer bytes" in swap_message

    # Substitute policy metadata while retaining a valid array digest and shape metadata.
    changed_meta = dict(metadata)
    changed_meta["policy"] = "text-no-added-v1"
    policy_array, policy_meta = write_pair(out, "policy-metadata-substitution", array, changed_meta)
    accepted, policy_message = prove_case(out, "policy-metadata-substitution", policy_array, policy_meta)
    assert not accepted and "metadata field 'policy'" in policy_message

    # Exercise the real teacher's added-token and EOS policy from the accepted production pair.
    eos_teacher = teacher.token_to_id("</s>")
    target = Tokenizer.from_file(str(TARGET))
    eos_target = target.token_to_id("<|endoftext|>")
    assert eos_teacher == 2 and eos_target == 0
    assert metadata["eos_pairs"] == {str(eos_teacher): eos_target}
    assert int(array[eos_teacher]) == eos_target
    non_eos_added = sorted(added_ids - {eos_teacher})
    assert len(added_ids) == 1000 and len(non_eos_added) == 999
    assert all(int(array[token_id]) == -1 for token_id in non_eos_added)
    added_check = proof.validate_added_token_exclusions(
        array, metadata, teacher_tokenizer=teacher,
        teacher_eos_id=eos_teacher, target_eos_id=eos_target)
    assert added_check["teacher_added_excluded"] == len(non_eos_added)

    result = {
        "status": "PASS",
        "classification": "HOST_CPU_TOKENIZER_ONLY",
        "production_projection_sha256": actual_sha,
        "original_full_proof": {"accepted": original_accepted,
                                 "mapping_rebuilt_from_pinned_tokenizers": True},
        "ordinary_row_forgery": {"row": 1000, "from": 2, "to": 3,
                                 "mapped_count_preserved": True, "accepted": False,
                                 "rejection": ordinary_message},
        "count_preserving_row_swap": {"rows": [left, right],
                                       "sorted_projection_unchanged": True,
                                       "mapped_count_preserved": True, "accepted": False,
                                       "rejection": swap_message},
        "policy_metadata_substitution": {"policy": "text-no-added-v1",
                                         "array_unchanged": True, "accepted": False,
                                         "rejection": policy_message},
        "production_added_token_eos": {"teacher_eos_id": eos_teacher,
                                       "target_eos_id": eos_target,
                                       "teacher_added_tokens": len(added_ids),
                                       "non_eos_added_excluded": len(non_eos_added),
                                       "policy_check": added_check},
        "scope_limits": ["No model inference, weights, GPU, training, private or held-out text, emulator, simulator, or physical console."],
    }
    (out / "challenge-results.json").write_text(
        json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
