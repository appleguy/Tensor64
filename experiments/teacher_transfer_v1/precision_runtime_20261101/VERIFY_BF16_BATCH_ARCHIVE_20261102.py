"""Offline source-pinned readback of historical LFM2.5 BF16 / Q8 experiments.

Stdlib-only. Never starts models, uses GPU, loads original C1 text, or
treats parked teacher outputs as student-training targets. Does not print IDs.
"""
from __future__ import annotations
import ast
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = {
    "baseline": ("BF16-BATCH-20261101-01_SCORING_OUTPUT_BATCH_RECEIPT.json",
                 "571e910a20e88b9201a4319e04baba122733b620c508110df7943071cbd18c9b"),
    "exactlen": ("BF16-EXACTLEN-BATCH-20261101-02_SCORING_OUTPUT_BATCH_RECEIPT.json",
                 "b909fc121f38a904df5a1d9cbd5b4103c6940137dcfd5e6583a2d86aec563690"),
    "end": ("BF16-EXACTLEN-BATCH-20261101-02_SUPERVISOR_END.json", None),
    "profile": ("BF16-PERF-20261101-01_SCORING_OUTPUT_PROFILE_RECEIPT.json",
                "ae55e32dacc42013f7b5ce170e518a3ec2b723546f42b5008a4b3e45301b3082"),
    "executed_source": ("BF16-EXACTLEN-BATCH-20261101-02_WRX_EXECUTED_V2.py",
                        "a40bfb3333b3df03a38d97714b3c879d00f99f56b22d784fa839b4b886179680"),
}
C1 = "ce23cce2cb3ac015b9d435ccbad08d876af008466ca169880dad07e32b20dcd9"
BF16 = "c9b9e3c4b3be50b576e6da8c02de1b4223614ffe131d812abf92bb84421f6217"
ORACLE = "0fcbd78a8ac1757e94161fae8ba4bf5f662cefac8bec797b0931a0745bdf44aa"
MAX_ACCEPTABLE = 1e-4


def check():
    parts = {}
    for name, (rel, expected) in FILES.items():
        path = HERE / rel
        blob = path.read_bytes()
        measured = hashlib.sha256(blob).hexdigest()
        if expected is not None and measured != expected:
            raise ValueError("source receipt/source hash changed: " + name)
        parts[name] = blob if name == "executed_source" else json.loads(blob)
    ast.parse(parts["executed_source"], filename="executed_source")
    for kind in ("baseline", "exactlen"):
        row = parts[kind]
        assert row["source_rows"] == 660
        assert row["source_contexts"] == 26
        assert row["checkpoint_BF16_sha256"] == BF16
        assert row["source_C1_requests_sha256"] == C1
        assert row["original_BF16_full_logp_reference_sha256"] == ORACLE
        assert row["student_training_approved"] is False
        assert row["GPU_uuid"] == "GPU-67dee5f9-d668-a5de-60c4-44fc348051f3"
        trials = row["trials_by_batch_size"]
        assert set(trials) == {"1", "2", "4"}
        assert trials["1"]["maximum_logp_error_against_original"] == 0
        assert trials["2"]["maximum_logp_error_against_original"] > MAX_ACCEPTABLE
        assert trials["4"]["maximum_logp_error_against_original"] > MAX_ACCEPTABLE
    exact = parts["exactlen"]["trials_by_batch_size"]
    assert exact["1"]["forward_calls"] == 26
    assert exact["2"]["forward_calls"] == exact["4"]["forward_calls"] == 20
    assert exact["2"]["maximum_logp_error_against_original"] == exact["4"]["maximum_logp_error_against_original"]
    assert abs(exact["2"]["maximum_logp_error_against_original"] - 3.728973388671875) < 1e-12
    assert parts["end"]["run_exit"] == 0
    assert parts["end"]["released"]["newrow"].split("\t", 2)[:2] == ["2", "free"]
    vector = parts["profile"]
    assert vector["C1_scored_native_rows"] == 660
    assert vector["source_C1_requests_sha256"] == C1
    assert vector["model_BF16_sha256"] == BF16
    assert vector["original_full_native_oracle_sha256"] == ORACLE
    assert vector["source_student_training_approved"] is False
    assert vector["baseline_individual_CPU_transfer_calls_per_pass"] == 660
    assert vector["optimized_vector_CPU_transfer_calls_per_pass"] == 26
    assert vector["vectorized_vs_original_median_speedup"] > 1.0
    assert vector["measured"]["scalar"]["max_abs_native_full_logp_deviation"] == 0
    assert vector["measured"]["vector"]["max_abs_native_full_logp_deviation"] == 0
    assert vector["measured"]["scalar"]["unique_output_sha256"] == vector["measured"]["vector"]["unique_output_sha256"]

    return {
        "C1_full_native_rows": 660,
        "BF16_model_source_SHA256": BF16,
        "exact_length_batches_2_and_4_rejected": True,
        "exact_length_max_error_nats": exact["2"]["maximum_logp_error_against_original"],
        "vector_transfer_versus_scalar_speedup": round(vector["vectorized_vs_original_median_speedup"], 6),
        "vector_transfer_full_output_identical": True,
        "original_gpu2_supervisor_exit": 0,
        "gpu_inference_run_by_archive_verifier": False,
        "student_training_authorized": False,
    }


if __name__ == "__main__":
    print("VERIFIED_HISTORICAL_BF16_SOURCE_ARCHIVE", json.dumps(check(), sort_keys=True))
