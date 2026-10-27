"""CPU regressions for path-based architecture normalization and scheduled KD weights."""
import hashlib
import json
from pathlib import Path

from experiments.t64_quality import train_t64cs as trainer
from experiments.t64_quality.test_train_t64cs_accum_ramp_v1 import ARCH, run


REPO = Path(__file__).resolve().parents[2]
LIGHTNING_DESIGN = REPO / "experiments/teacher_transfer_v1/lightning16k_moe_engram_rank128_arch_draft_v1.json"
LIGHTNING_OVERRIDE = REPO / "experiments/teacher_transfer_v1/lightning16k_moe_engram_rank128_arch_runtime_override_v1.json"


def test_lightning_arch_design_normalizes_to_pinned_override():
    overrides, provenance = trainer.resolve_arch_overrides(None, LIGHTNING_DESIGN, 16384, 512)
    assert "vocab_size" not in overrides
    assert "max_seq_len" not in overrides
    assert provenance["design_sha256"] == hashlib.sha256(LIGHTNING_DESIGN.read_bytes()).hexdigest()
    assert provenance["runtime_override_json"].encode("utf-8") == LIGHTNING_OVERRIDE.read_bytes()
    assert provenance["runtime_override_sha256"] == hashlib.sha256(LIGHTNING_OVERRIDE.read_bytes()).hexdigest()


def test_arch_file_asserts_injected_values_before_stripping(tmp_path):
    design = tmp_path / "design.json"
    design.write_text(json.dumps({**ARCH, "vocab_size": 64, "max_seq_len": 512}))
    overrides, _ = trainer.resolve_arch_overrides(None, design, 64, 512)
    assert overrides == ARCH

    design.write_text(json.dumps({**ARCH, "vocab_size": 63, "max_seq_len": 512}))
    try:
        trainer.resolve_arch_overrides(None, design, 64, 512)
    except ValueError as exc:
        assert "vocab_size" in str(exc)
    else:
        raise AssertionError("mismatched injected vocabulary must fail closed")

    design.write_text(json.dumps({**ARCH, "vocab_size": 64, "max_seq_len": 256}))
    try:
        trainer.resolve_arch_overrides(None, design, 64, 512)
    except ValueError as exc:
        assert "max_seq_len" in str(exc)
    else:
        raise AssertionError("mismatched injected context must fail closed")


def test_arch_file_cli_records_design_and_runtime_override_hashes(tmp_path):
    design = tmp_path / "tiny_design.json"
    design.write_text(json.dumps({**ARCH, "vocab_size": 64, "max_seq_len": 512}))
    run(tmp_path, "arch_file_run", ["--steps", "1"], arch_file=design)
    save = tmp_path / "arch_file_run"
    meta = json.loads((save / "run_meta.json").read_text())
    expected, provenance = trainer.resolve_arch_overrides(None, design, 64, 512)
    assert meta["arch_config"]["vocab_size"] == 64
    assert meta["arch_config"]["max_seq_len"] == 512
    assert meta["arch_provenance"]["design_sha256"] == provenance["design_sha256"]
    assert meta["arch_provenance"]["runtime_override_sha256"] == provenance["runtime_override_sha256"]
    assert set(expected).isdisjoint({"vocab_size", "max_seq_len"})

    # Equivalent runtime kwargs do not excuse a changed source-design pin on resume.
    design.write_text(json.dumps({**ARCH, "vocab_size": 64, "max_seq_len": 512}, indent=2))
    try:
        run(tmp_path, "arch_file_run", ["--steps", "1"], arch_file=design)
    except ValueError as exc:
        assert "design_sha256" in str(exc)
    else:
        raise AssertionError("changed design-file bytes must not resume the prior checkpoint")


def test_kd_ramp_knots_interpolation_and_discrete_dose():
    n, peak = 21, 0.5
    assert trainer.kd_lambda_at(0, n, peak, "ramp-10-90-v1") == 0.0
    assert trainer.kd_lambda_at(1, n, peak, "ramp-10-90-v1") == 0.25
    assert trainer.kd_lambda_at(2, n, peak, "ramp-10-90-v1") == peak
    assert trainer.kd_lambda_at(18, n, peak, "ramp-10-90-v1") == peak
    assert abs(trainer.kd_lambda_at(19, n, peak, "ramp-10-90-v1") - 0.25) < 1e-12
    assert trainer.kd_lambda_at(20, n, peak, "ramp-10-90-v1") == 0.0
    mean_1526 = sum(trainer.kd_lambda_at(i, 1526, peak, "ramp-10-90-v1") for i in range(1526)) / 1526
    assert abs(mean_1526 - 0.45) < 0.001


def test_kd_ramp_requires_valid_global_step():
    for args in ((0, 0, 0.5, "ramp-10-90-v1"), (2, 2, 0.5, "ramp-10-90-v1"),
                 (0, 1, 0.5, "ramp-10-90-v1"), (0, 4, 1.1, "ramp-10-90-v1")):
        try:
            trainer.kd_lambda_at(*args)
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid KD schedule arguments accepted: {args!r}")
