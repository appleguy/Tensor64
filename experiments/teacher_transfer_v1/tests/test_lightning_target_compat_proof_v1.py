"""Synthetic structural checks for the Global-mass target compatibility gate."""
from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from experiments.teacher_transfer_v1 import lightning_target_compat_proof_v1 as proof


def test_item_membership_digest_does_not_depend_on_token_counts():
    rows = [("train", "a" * 64), ("selection", "b" * 64)]
    assert proof.membership_digest(rows) == proof.membership_digest(rows)
    source = proof.token_stream_digest("1" * 64, "train", [[1, 2, 3], [4]])
    target = proof.token_stream_digest("2" * 64, "train", [[8], [9, 10, 11]])
    assert source != target


def test_membership_digest_rejects_malformed_ids_and_split_fields():
    with pytest.raises(ValueError, match="lowercase 64-character"):
        proof.membership_digest([("train", "not-a-digest")])
    with pytest.raises(ValueError, match="single TSV fields"):
        proof.membership_digest([("train\tselection", "a" * 64)])


def test_pin_set_selects_globalmass_and_rejects_retired_target():
    pinned = {"source": proof.EXPECTED_SOURCE_TOKENIZER_SHA256,
              "teacher": proof.EXPECTED_TEACHER_TOKENIZER_SHA256,
              "target": proof.EXPECTED_TARGET_TOKENIZER_SHA256}
    proof.validate_tokenizer_pins(pinned)
    pinned["target"] = proof.RETIRED_TARGET_TOKENIZER_SHA256
    with pytest.raises(ValueError, match="retired 1888 target tokenizer rejected"):
        proof.validate_tokenizer_pins(pinned)


@pytest.mark.parametrize("name", ["source", "teacher", "target"])
def test_pin_set_rejects_any_altered_tokenizer(name):
    pinned = {"source": proof.EXPECTED_SOURCE_TOKENIZER_SHA256,
              "teacher": proof.EXPECTED_TEACHER_TOKENIZER_SHA256,
              "target": proof.EXPECTED_TARGET_TOKENIZER_SHA256}
    pinned[name] = "0" * 64
    with pytest.raises(ValueError, match="differ from the pinned"):
        proof.validate_tokenizer_pins(pinned)


def test_token_stream_digest_rejects_invalid_ids_and_hash():
    with pytest.raises(ValueError, match="tokenizer SHA-256"):
        proof.token_stream_digest("bad", "train", [[1]])
    with pytest.raises(ValueError, match="unsigned 32-bit"):
        proof.token_stream_digest("1" * 64, "train", [[-1]])


def _meta_for(projection: np.ndarray) -> dict:
    import io
    buf = io.BytesIO()
    np.save(buf, projection, allow_pickle=False)
    return {"teacher_tokenizer_sha256": "1" * 64,
            "student_tokenizer_sha256": "2" * 64,
            "teacher_vocab_tokenizer": 3,
            "logits_dim": len(projection), "student_vocab": 4,
            "mapped_rows": int(np.count_nonzero(projection >= 0)),
            "unmapped_rows": int(np.count_nonzero(projection == -1)),
            "projection_sha256": hashlib.sha256(buf.getvalue()).hexdigest()}


def test_projection_accepts_bound_map_and_reports_unmapped_rows():
    projection = np.asarray([0, 1, -1, 3], dtype=np.int64)
    checked = proof.validate_projection(projection, _meta_for(projection),
                                        teacher_sha256="1" * 64,
                                        target_sha256="2" * 64,
                                        teacher_vocab_size=3,
                                        target_vocab_size=4, expected_logits_dim=4)
    assert checked["mapped_rows"] == 3 and checked["unmapped_rows"] == 1


def test_eos_mapping_must_bind_teacher_separator_to_target_eos():
    proof.validate_eos_binding(2, 0, {"eos_pairs": {"2": 0}})
    proof.validate_eos_binding(0, 1, {"shared_special_kept": {"0": 1}})
    with pytest.raises(ValueError, match="does not bind teacher EOS"):
        proof.validate_eos_binding(2, 0, {"eos_pairs": {"2": 3}})


class _AddedToken:
    def __init__(self, content):
        self.content = content


class _TeacherTokenizer:
    def get_added_tokens_decoder(self):
        return {2: _AddedToken("</s>"), 3: _AddedToken("<think>"), 4: _AddedToken("<|extra|>")}


def _added_meta():
    return {"policy": "shared-specials-v1+eos-pair", "eos_pairs": {"2": 0},
            "shared_special_kept": {"2": 0}, "teacher_added_tokens": 3,
            "teacher_added_excluded": 2}


def test_added_token_rows_require_explicit_eos_only():
    projection = np.asarray([-1, -1, 0, -1, -1, 5], dtype=np.int64)
    checked = proof.validate_added_token_exclusions(
        projection, _added_meta(), teacher_tokenizer=_TeacherTokenizer(),
        teacher_eos_id=2, target_eos_id=0)
    assert checked == {"teacher_added_tokens": 3, "teacher_added_excluded": 2,
                       "eos_teacher_id": 2, "eos_target_id": 0}
    projection[3] = 1
    with pytest.raises(ValueError, match="violates added-token exclusion"):
        proof.validate_added_token_exclusions(
            projection, _added_meta(), teacher_tokenizer=_TeacherTokenizer(),
            teacher_eos_id=2, target_eos_id=0)


@pytest.mark.parametrize("field,value,match", [
    ("policy", "text-no-added-v1", "does not declare"),
    ("eos_pairs", {"2": 1}, "EOS pair"),
    ("shared_special_kept", {"2": 1}, "kept-special set"),
    ("teacher_added_tokens", 4, "added-token count"),
    ("teacher_added_excluded", 1, "exclusion count"),
])
def test_added_token_metadata_tampering_fails_closed(field, value, match):
    meta = _added_meta()
    meta[field] = value
    projection = np.asarray([-1, -1, 0, -1, -1], dtype=np.int64)
    with pytest.raises(ValueError, match=match):
        proof.validate_added_token_exclusions(
            projection, meta, teacher_tokenizer=_TeacherTokenizer(),
            teacher_eos_id=2, target_eos_id=0)


def test_p1_map_imports_without_torch_installed_or_shimmed():
    root = Path(__file__).resolve().parents[3]
    script = ("import builtins, sys\n"
              "import importlib\n"
              "original = builtins.__import__\n"
              "def guarded(name, *args, **kwargs):\n"
              "    if name == 'torch' or name.startswith('torch.'):\n"
              "        raise AssertionError('tokenizer-only import attempted to load torch')\n"
              "    return original(name, *args, **kwargs)\n"
              "builtins.__import__ = guarded\n"
              "sys.path.insert(0, %r)\n"
              "import teacher_p1_map\n"
              "importlib.import_module('experiments.teacher_transfer_v1.lightning_target_compat_proof_v1')\n"
              "assert not any(name == 'torch' or name.startswith('torch.') for name in sys.modules)\n") % str(root / "experiments/teacher_transfer_v1")
    subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True)


def _production_pair_paths():
    private = Path("/Volumes/NVM/Tensor64-Private/working/training_panel")
    review = Path("/Volumes/NVM/AI_Agent_Runtime/tmp/sco65-review-2u0b2x_v")
    paths = {
        "source": private / "distillation_tokenizer_20261022/teacher_landscape_20261023/tokenizer_design_v1/t64_qwen_mix_16384.tokenizer.json",
        "teacher": private / "distillation_tokenizer_20261022/teacher_landscape_20261023/downloads/nemotron-3.5-lightning-30B-A3B-Base/tokenizer.json",
        "target": private / "lightning16k_tokenizer_stage1_v1/train_only_clean_04/global_mass.tokenizer.json",
        "projection": Path("/Volumes/NVM/AI_Agent_Runtime/tmp/t64-sco59-globalmass-proof-20261029/p1-map/lightning_to_globalmass_clean04.P1_projection.npy"),
        "meta": Path("/Volumes/NVM/AI_Agent_Runtime/tmp/t64-sco59-globalmass-proof-20261029/p1-map/lightning_to_globalmass_clean04.P1_meta.json"),
        "fixture": review / "synthetic.jsonl",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        pytest.skip("pinned production tokenizer/P1 evidence is unavailable: " + ", ".join(missing))
    return paths


def _write_rehashed_pair(root: Path, name: str, projection: np.ndarray, meta: dict):
    array_path = root / f"{name}.P1_projection.npy"
    meta_path = root / f"{name}.P1_meta.json"
    buffer = io.BytesIO()
    np.save(buffer, projection, allow_pickle=False)
    forged_meta = dict(meta)
    forged_meta["projection_sha256"] = hashlib.sha256(buffer.getvalue()).hexdigest()
    array_path.write_bytes(buffer.getvalue())
    meta_path.write_text(json.dumps(forged_meta, sort_keys=True), encoding="utf-8")
    return array_path, meta_path


def test_proof_accepts_original_production_pair_and_rejects_rehashed_forgery_and_swap(tmp_path):
    tokenizers = pytest.importorskip("tokenizers", reason="actual HF tokenizers dependency unavailable")
    paths = _production_pair_paths()
    projection = np.load(paths["projection"], allow_pickle=False)
    meta = json.loads(paths["meta"].read_text(encoding="utf-8"))
    assert hashlib.sha256(paths["projection"].read_bytes()).hexdigest() == (
        "b9df9a9f9af13db3e1a1f2092fc90286b0976bad05aae0fe7c29d3747bf7342e")

    valid = proof.prove(paths["source"], paths["teacher"], paths["target"],
                        paths["projection"], paths["meta"], paths["fixture"],
                        "synthetic", tmp_path / "proof-valid")
    assert valid["projection"]["mapping_rebuilt_from_pinned_tokenizers"] is True
    assert valid["projection"]["projection_sha256"] == meta["projection_sha256"]
    assert valid["eos_binding"]["added_token_policy_verified"]["eos_teacher_id"] == 2
    assert valid["eos_binding"]["added_token_policy_verified"]["eos_target_id"] == 0
    assert valid["eos_binding"]["added_token_policy_verified"]["teacher_added_excluded"] == 999

    forged = projection.copy()
    assert int(forged[1000]) == 2  # Ordinary row from the reviewed production array.
    forged[1000] = 3
    assert np.count_nonzero(forged >= 0) == np.count_nonzero(projection >= 0)
    forged_array, forged_meta = _write_rehashed_pair(tmp_path, "forged", forged, meta)
    with pytest.raises(ValueError, match="full P1 map rebuilt from pinned tokenizer bytes"):
        proof.prove(paths["source"], paths["teacher"], paths["target"],
                    forged_array, forged_meta, paths["fixture"], "synthetic",
                    tmp_path / "proof-forged")

    teacher = tokenizers.Tokenizer.from_file(str(paths["teacher"]))
    added_ids = {int(token_id) for token_id in teacher.get_added_tokens_decoder()}
    ordinary = [int(row) for row in np.flatnonzero((projection >= 0))
                if int(row) not in added_ids]
    left = ordinary[0]
    right = next(row for row in ordinary[1:] if projection[row] != projection[left])
    swapped = projection.copy()
    swapped[left], swapped[right] = projection[right], projection[left]
    assert np.array_equal(np.sort(swapped), np.sort(projection))
    swapped_array, swapped_meta = _write_rehashed_pair(tmp_path, "swapped", swapped, meta)
    with pytest.raises(ValueError, match="full P1 map rebuilt from pinned tokenizer bytes"):
        proof.prove(paths["source"], paths["teacher"], paths["target"],
                    swapped_array, swapped_meta, paths["fixture"], "synthetic",
                    tmp_path / "proof-swapped")


@pytest.mark.parametrize("mutation,match", [
    ("teacher", "different teacher"),
    ("target", "different target"),
    ("rows", "row count"),
    ("pinned_rows", "pinned Lightning logits width"),
    ("teacher_vocab", "teacher vocabulary size"),
    ("student_vocab", "target vocabulary size"),
    ("mapped_rows", "mapped-row count"),
    ("unmapped_rows", "unmapped-row count"),
    ("id", "outside"),
    ("digest", "content hash"),
])
def test_projection_rejects_map_binding_and_shape_tampering(mutation, match):
    projection = np.asarray([0, 1, -1, 3], dtype=np.int64)
    meta = _meta_for(projection)
    expected_dim = 4
    if mutation == "teacher":
        meta["teacher_tokenizer_sha256"] = "9" * 64
    elif mutation == "target":
        meta["student_tokenizer_sha256"] = "9" * 64
    elif mutation == "rows":
        meta["logits_dim"] += 1
    elif mutation == "pinned_rows":
        expected_dim = 5
    elif mutation == "teacher_vocab":
        meta["teacher_vocab_tokenizer"] = 4
    elif mutation == "student_vocab":
        meta["student_vocab"] = 5
    elif mutation in ("mapped_rows", "unmapped_rows"):
        meta[mutation] += 1
    elif mutation == "id":
        projection[1] = 4
        meta = _meta_for(projection)
    else:
        meta["projection_sha256"] = "0" * 64
    with pytest.raises(ValueError, match=match):
        proof.validate_projection(projection, meta, teacher_sha256="1" * 64,
                                  target_sha256="2" * 64, teacher_vocab_size=3,
                                  target_vocab_size=4,
                                  expected_logits_dim=expected_dim)


def test_actual_tokenizers_dependency_roundtrips_synthetic_unicode():
    tokenizers = pytest.importorskip("tokenizers", reason="actual HF tokenizers dependency unavailable")
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    texts = ["alpha beta", "café — 42", "emoji 🙂 and tabs\t"]
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(texts, trainers.BpeTrainer(
        vocab_size=300, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
    for i, text in enumerate(texts):
        ids = proof.checked_encode_decode(tok, text, f"synthetic {i}")
        assert tok.decode(ids, skip_special_tokens=False) == text
