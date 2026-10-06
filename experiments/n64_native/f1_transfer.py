"""Deterministic Falcon-H1 -> Tensor64 F1 transfer contract.

This module freezes geometry and provenance only. It does not download the
source checkpoint or claim candidate-exact numeric fidelity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from tensor64_codesign.training_experiment import build_training_experiment


SOURCE_REPO = "tiiuae/Falcon-H1-Tiny-90M-Instruct"
SOURCE_REVISION = "e6389502a0b12cd8da894b395ba5bf7436873b16"
SOURCE_LAYERS = 24
SOURCE_DIM = 512
SOURCE_FFN_DIM = 768
SOURCE_MAMBA_INNER = 768
SOURCE_MAMBA_STATE = 64
SOURCE_MAMBA_HEADS = 24
SOURCE_MAMBA_HEAD_DIM = 32
SOURCE_QUERY_HEADS = 8
SOURCE_KV_HEADS = 2
SOURCE_ATTN_HEAD_DIM = 64
SOURCE_VOCAB = 32768
SOURCE_CONV_KERNEL = 4
SOURCE_EMBEDDING_MULTIPLIER = 0.11083984375
SOURCE_LM_HEAD_MULTIPLIER = 0.078125

TARGET_LAYERS = 12
TARGET_DIM = 512
TARGET_FFN_DIM = 512
TARGET_MAMBA_INNER = 512
TARGET_MAMBA_STATE = 32
TARGET_MAMBA_HEADS = 16
TARGET_HEAD_RANK = 128

# Preserve both endpoints while sampling depth nearly uniformly.
TARGET_TO_SOURCE_LAYERS = (0, 2, 4, 6, 8, 10, 13, 15, 17, 19, 21, 23)


@dataclass(frozen=True)
class F1TransferPlan:
    source_repo: str = SOURCE_REPO
    source_revision: str = SOURCE_REVISION
    target_to_source_layers: tuple[int, ...] = TARGET_TO_SOURCE_LAYERS
    ffn_channels: tuple[int, ...] = tuple(range(TARGET_FFN_DIM))
    mamba_heads: tuple[int, ...] = tuple(range(TARGET_MAMBA_HEADS))
    mamba_state_coordinates: tuple[int, ...] = tuple(range(TARGET_MAMBA_STATE))
    output_head_init: str = "truncated_svd_rank_128_of_tied_embedding"

    def validate(self) -> None:
        if len(self.target_to_source_layers) != TARGET_LAYERS:
            raise ValueError("F1 transfer must map exactly 12 target layers")
        if self.target_to_source_layers[0] != 0:
            raise ValueError("F1 transfer must preserve the first Falcon layer")
        if self.target_to_source_layers[-1] != SOURCE_LAYERS - 1:
            raise ValueError("F1 transfer must preserve the final Falcon layer")
        if tuple(sorted(set(self.target_to_source_layers))) != self.target_to_source_layers:
            raise ValueError("F1 source layer map must be strictly increasing")
        if len(self.ffn_channels) != TARGET_FFN_DIM:
            raise ValueError("F1 FFN transfer must retain exactly 512 channels")
        if len(self.mamba_heads) != TARGET_MAMBA_HEADS:
            raise ValueError("F1 Mamba transfer must retain exactly 16 heads")
        if len(self.mamba_state_coordinates) != TARGET_MAMBA_STATE:
            raise ValueError("F1 Mamba transfer must retain exactly 32 state coordinates")
        if self.output_head_init != "truncated_svd_rank_128_of_tied_embedding":
            raise ValueError("F1 v1 output head initialization must remain deterministic")


def source_mamba_projection_rows(plan: F1TransferPlan = F1TransferPlan()) -> tuple[int, ...]:
    """Rows from Falcon's [z768, x768, B64, C64, dt24] input projection."""
    plan.validate()
    z = tuple(head * SOURCE_MAMBA_HEAD_DIM + channel
              for head in plan.mamba_heads
              for channel in range(SOURCE_MAMBA_HEAD_DIM))
    x_base = SOURCE_MAMBA_INNER
    x = tuple(x_base + row for row in z)
    b_base = 2 * SOURCE_MAMBA_INNER
    b = tuple(b_base + state for state in plan.mamba_state_coordinates)
    c_base = b_base + SOURCE_MAMBA_STATE
    c = tuple(c_base + state for state in plan.mamba_state_coordinates)
    dt_base = c_base + SOURCE_MAMBA_STATE
    dt = tuple(dt_base + head for head in plan.mamba_heads)
    rows = z + x + b + c + dt
    if len(rows) != 1104:
        raise ValueError("F1 Mamba input row selection must produce 1104 rows")
    return rows


def source_conv_channels(plan: F1TransferPlan = F1TransferPlan()) -> tuple[int, ...]:
    """Channels from Falcon's depthwise conv [x768, B64, C64]."""
    plan.validate()
    x = tuple(range(TARGET_MAMBA_INNER))
    b_base = SOURCE_MAMBA_INNER
    b = tuple(b_base + state for state in plan.mamba_state_coordinates)
    c_base = b_base + SOURCE_MAMBA_STATE
    c = tuple(c_base + state for state in plan.mamba_state_coordinates)
    channels = x + b + c
    if len(channels) != 576:
        raise ValueError("F1 convolution selection must produce 576 channels")
    return channels


def transfer_spec(plan: F1TransferPlan = F1TransferPlan()) -> dict[str, Any]:
    """Serializable transfer recipe used by the future checkpoint loader."""
    plan.validate()
    return {
        "artifact_kind": "tensor64_f1_transfer_spec",
        "schema_version": 1,
        "source": {
            "repo": plan.source_repo,
            "revision": plan.source_revision,
            "layers": SOURCE_LAYERS,
            "hidden_size": SOURCE_DIM,
            "vocabulary_size": SOURCE_VOCAB,
            "embedding_multiplier": SOURCE_EMBEDDING_MULTIPLIER,
            "lm_head_multiplier": SOURCE_LM_HEAD_MULTIPLIER,
        },
        "target": {
            "layers": TARGET_LAYERS,
            "hidden_size": TARGET_DIM,
            "ffn_hidden_size": TARGET_FFN_DIM,
            "mamba_inner": TARGET_MAMBA_INNER,
            "mamba_state": TARGET_MAMBA_STATE,
            "mamba_heads": TARGET_MAMBA_HEADS,
            "head_rank": TARGET_HEAD_RANK,
        },
        "layer_map": list(plan.target_to_source_layers),
        "direct_copy": [
            "embedding",
            "attention.q_proj",
            "attention.k_proj",
            "attention.v_proj",
            "attention.out_proj",
            "operator_norm",
            "ffn_norm",
            "final_norm",
        ],
        "structured_slice": {
            "ffn_channels": {"source_start": 0, "count": TARGET_FFN_DIM},
            "mamba_heads": {"source_start": 0, "count": TARGET_MAMBA_HEADS},
            "mamba_state_coordinates": {
                "source_start": 0,
                "count": TARGET_MAMBA_STATE,
            },
            "mamba_input_projection_segments": [
                {"name": "z", "source_start": 0, "count": TARGET_MAMBA_INNER},
                {
                    "name": "x",
                    "source_start": SOURCE_MAMBA_INNER,
                    "count": TARGET_MAMBA_INNER,
                },
                {
                    "name": "B",
                    "source_start": 2 * SOURCE_MAMBA_INNER,
                    "count": TARGET_MAMBA_STATE,
                },
                {
                    "name": "C",
                    "source_start": 2 * SOURCE_MAMBA_INNER + SOURCE_MAMBA_STATE,
                    "count": TARGET_MAMBA_STATE,
                },
                {
                    "name": "dt",
                    "source_start": (
                        2 * SOURCE_MAMBA_INNER + 2 * SOURCE_MAMBA_STATE
                    ),
                    "count": TARGET_MAMBA_HEADS,
                },
            ],
            "mamba_output_projection_columns": {
                "source_start": 0,
                "count": TARGET_MAMBA_INNER,
            },
            "mamba_conv_segments": [
                {"name": "x", "source_start": 0, "count": TARGET_MAMBA_INNER},
                {
                    "name": "B",
                    "source_start": SOURCE_MAMBA_INNER,
                    "count": TARGET_MAMBA_STATE,
                },
                {
                    "name": "C",
                    "source_start": SOURCE_MAMBA_INNER + SOURCE_MAMBA_STATE,
                    "count": TARGET_MAMBA_STATE,
                },
            ],
            "mamba_a_d_dt_indices": {
                "source_start": 0,
                "count": TARGET_MAMBA_HEADS,
            },
        },
        "output_head": {
            "method": plan.output_head_init,
            "source": "model.embed_tokens.weight",
            "rank": TARGET_HEAD_RANK,
            "factorization_contract": (
                "For raw tied source weight E[vocab,hidden], first form the "
                "effective source output matrix E_out = E * lm_head_multiplier. "
                "Compute deterministic rank-128 SVD E_out ~= U S Vh; initialize "
                "head_v = U[:, :128] * sqrt(S[:128]) and head_u = "
                "sqrt(S[:128])[:, None] * Vh[:128, :]. The target input embedding "
                "is independently initialized as E * embedding_multiplier."
            ),
        },
        "numeric_fidelity": "topology_float",
        "quality_join_eligible": False,
    }


def build_topology_training_experiment(
    *,
    candidate: dict[str, Any],
    dataset: dict[str, Any],
    seed: int,
    training_tokens: int,
    source_revision: str,
) -> dict[str, Any]:
    """Build fail-closed F1 training provenance before target numerics exist."""
    return build_training_experiment(
        candidate=candidate,
        fidelity="topology_faithful",
        implementation={
            "name": "mlx-f1-transferred-topology-float-v1",
            "architecture_family": "f1_falcon_derived_student",
            "source_revision": source_revision,
            "numeric_fidelity": "topology_float",
        },
        dataset=dataset,
        seed=seed,
        training_tokens=training_tokens,
    )
