"""CPU checks for opt-in text-only KD target exclusion and cache projection pins."""
import contextlib
import io
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from experiments.t64_quality import kd_loss_v1, train_t64cs
from experiments.t64_quality.test_train_t64cs_accum_ramp_v1 import run


POLICY = "text-no-added-v1"
SHA256 = "a" * 64


def _call_args(extra):
    old_argv = sys.argv
    sys.argv = ["train_t64cs.py", "--data-dir", "/unused", "--save-dir", "/unused", *extra]
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            train_t64cs.main()
    finally:
        sys.argv = old_argv


@pytest.mark.parametrize(
    "extra",
    [
        ["--kd-exclude-target-id", "0", "--kd-cache", "cache",
         "--kd-require-projection-policy", POLICY, "--kd-require-projection-sha256", SHA256],
        ["--kd-exclude-target-id", "0", "--kd-semantics", "per-position",
         "--kd-require-projection-policy", POLICY, "--kd-require-projection-sha256", SHA256],
        ["--kd-exclude-target-id", "0", "--kd-cache", "cache", "--kd-semantics", "per-position",
         "--kd-require-projection-policy", POLICY],
        ["--kd-exclude-target-id", "0", "--kd-cache", "cache", "--kd-semantics", "per-position",
         "--kd-require-projection-sha256", SHA256],
        ["--kd-exclude-target-id", "-1", "--kd-cache", "cache", "--kd-semantics", "per-position",
         "--kd-require-projection-policy", POLICY, "--kd-require-projection-sha256", SHA256],
    ],
)
def test_exclusion_argparse_rejects_invalid_requirements(extra):
    with pytest.raises(SystemExit) as exc:
        _call_args(extra)
    assert exc.value.code == 2


@pytest.mark.parametrize(
    "pin",
    [["--kd-require-projection-policy", POLICY], ["--kd-require-projection-sha256", SHA256]],
)
def test_projection_pins_without_cache_are_rejected(pin):
    with pytest.raises(SystemExit) as exc:
        _call_args(pin)
    assert exc.value.code == 2


class _SyntheticKDCache:
    def __init__(self, meta):
        self.meta = meta
        self.n_micro = 0


def _exercise_cache_pins(root: Path, *, policy: str, sha256: str):
    meta = {"teacher": {"projection_policy": policy, "projection_sha256": sha256}}

    def ctor(*_args):
        return _SyntheticKDCache(meta)

    extra = ["--steps", "1", "--kd-cache", "synthetic-cache",
             "--kd-require-projection-policy", POLICY,
             "--kd-require-projection-sha256", SHA256]
    with patch.object(kd_loss_v1, "KDCache", side_effect=ctor):
        return run(root, "train", extra)


def test_projection_policy_pin_mismatch_raises_quoted_value_error(tmp_path):
    with pytest.raises(ValueError) as exc:
        _exercise_cache_pins(tmp_path, policy="other-policy", sha256=SHA256)
    assert str(exc.value) == "KD cache projection_policy 'other-policy' != required 'text-no-added-v1'"


def test_projection_sha_pin_mismatch_raises_quoted_value_error(tmp_path):
    with pytest.raises(ValueError) as exc:
        _exercise_cache_pins(tmp_path, policy=POLICY, sha256="b" * 64)
    assert str(exc.value) == f"KD cache projection_sha256 {'b' * 64!r} != required {SHA256!r}"


def test_matching_projection_pins_pass(tmp_path):
    # The deliberately empty synthetic cache reaches the next cache-length guard;
    # that proves both matching pin comparisons passed.
    with pytest.raises(ValueError, match="KD cache is shorter than the run"):
        _exercise_cache_pins(tmp_path, policy=POLICY, sha256=SHA256)
