"""Provenance contract for controlled Tensor64 candidate training experiments."""

from __future__ import annotations

from typing import Any

from .ids import stable_id
from .model_candidate import validate_model_candidate_manifest

FIDELITIES = {"candidate_faithful", "topology_faithful", "proxy_hypothesis"}


class TrainingExperimentError(ValueError):
    """Raised when a training experiment could misstate candidate quality."""


def build_training_experiment(
    *,
    candidate: dict[str, Any] | None,
    fidelity: str,
    implementation: dict[str, Any],
    dataset: dict[str, Any],
    seed: int,
    training_tokens: int,
) -> dict[str, Any]:
    if fidelity not in FIDELITIES:
        raise TrainingExperimentError(f"unsupported fidelity {fidelity!r}")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise TrainingExperimentError("seed must be a non-negative integer")
    if (
        not isinstance(training_tokens, int)
        or isinstance(training_tokens, bool)
        or training_tokens <= 0
    ):
        raise TrainingExperimentError("training_tokens must be positive")
    if not isinstance(implementation, dict):
        raise TrainingExperimentError("implementation must be an object")
    implementation_name = implementation.get("name")
    implementation_family = implementation.get("architecture_family")
    source_revision = implementation.get("source_revision")
    numeric_fidelity = implementation.get("numeric_fidelity")
    if not all(isinstance(v, str) and v for v in (
        implementation_name,
        implementation_family,
        source_revision,
    )):
        raise TrainingExperimentError(
            "implementation requires name, architecture_family, and source_revision"
        )
    if not isinstance(dataset, dict):
        raise TrainingExperimentError("dataset must be an object")
    dataset_id = dataset.get("dataset_id")
    manifest_sha256 = dataset.get("manifest_sha256")
    if not isinstance(dataset_id, str) or not dataset_id:
        raise TrainingExperimentError("dataset.dataset_id must be non-empty")
    if (
        not isinstance(manifest_sha256, str)
        or len(manifest_sha256) != 64
        or any(ch not in "0123456789abcdef" for ch in manifest_sha256)
    ):
        raise TrainingExperimentError(
            "dataset.manifest_sha256 must be a lowercase SHA-256"
        )

    candidate_id = None
    if fidelity in {"candidate_faithful", "topology_faithful"}:
        if candidate is None:
            raise TrainingExperimentError(
                f"{fidelity} experiment requires a candidate manifest"
            )
        validate_model_candidate_manifest(candidate)
        family = candidate["architecture"]["family"]
        if implementation_family != family:
            raise TrainingExperimentError(
                f"{fidelity} implementation family does not match candidate"
            )
        candidate_id = candidate["candidate_id"]
        if fidelity == "candidate_faithful" and numeric_fidelity != "candidate_exact":
            raise TrainingExperimentError(
                "candidate_faithful experiment requires numeric_fidelity=candidate_exact"
            )
    elif candidate is not None:
        raise TrainingExperimentError(
            "proxy_hypothesis experiment must not attach a candidate_id"
        )

    payload = {
        "fidelity": fidelity,
        "candidate_id": candidate_id,
        "implementation": {
            "name": implementation_name,
            "architecture_family": implementation_family,
            "source_revision": source_revision,
            **(
                {"numeric_fidelity": numeric_fidelity}
                if numeric_fidelity is not None
                else {}
            ),
        },
        "dataset": {
            "dataset_id": dataset_id,
            "manifest_sha256": manifest_sha256,
        },
        "seed": seed,
        "training_tokens": training_tokens,
    }
    return {
        "artifact_kind": "tensor64_training_experiment",
        "schema_version": 1,
        "experiment_id": stable_id("training_experiment", payload),
        **payload,
        "quality_join_eligible": fidelity == "candidate_faithful",
    }
