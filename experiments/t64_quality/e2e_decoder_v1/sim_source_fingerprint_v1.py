"""Content fingerprint and fixture gate for simulator-generated expectations."""
from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SIM_DEPS = [
    ROOT / "experiments/t64_quality/e2e_decoder_v1/sim_e2e_v1.py",
    ROOT / "experiments/t64_quality/e2e_decoder_v1/blobfmt.py",
    ROOT / "experiments/t64_quality/export_engram_v2.py",
]


def digest_files(root: Path, paths: list[Path]) -> str:
    """Hash each relative path and its bytes in the caller-provided stable order."""
    root = root.resolve()
    digest = hashlib.sha256()
    for path in paths:
        path = path.resolve()
        rel = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(rel + b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def sim_source_sha256() -> str:
    return digest_files(ROOT, SIM_DEPS)


def validate_fixture_source(expected_sha256: str | None, allow_legacy_fixture: bool = False) -> dict:
    """Require a matching source fingerprint, unless the caller explicitly allows legacy input."""
    actual = sim_source_sha256()
    if expected_sha256 == actual:
        status = "verified"
    elif expected_sha256 is None:
        status = "legacy_allowed_missing"
    else:
        status = "legacy_allowed_mismatch"

    if status != "verified" and not allow_legacy_fixture:
        if expected_sha256 is None:
            raise ValueError("simulator expected fixture is missing sim_source_sha256")
        raise ValueError(
            "simulator expected fixture source mismatch: "
            f"fixture={expected_sha256} current={actual}"
        )

    return {"status": status, "fixture_sha256": expected_sha256, "current_sha256": actual}
