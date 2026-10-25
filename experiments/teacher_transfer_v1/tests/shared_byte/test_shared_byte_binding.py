"""Synthetic/public-only tests for shared-byte tokenizer, scorer and budget bindings."""
from __future__ import annotations

import hashlib
import json
import math
import tempfile
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from experiments.teacher_transfer_v1 import shared_byte_bpb as shared
from experiments.teacher_transfer_v1 import shared_byte_binding as binding


def test_tokenizer_json_binding_emits_exact_public_bytes_and_checks_digest():
    tokenizer_path = ROOT / "experiments/t64_quality/tokenizer.json"
    digest = binding.sha256_file(tokenizer_path)
    encode = binding.build_tokenizer_encoder(tokenizer_path, digest)
    from experiments.teacher_transfer_v1.shared_byte_bpb import PUBLIC_DOCS

    text = PUBLIC_DOCS[7]  # Includes an emoji ZWJ sequence; source remains handcrafted/public.
    pieces = encode(text)
    assert b"".join(piece.data for piece in pieces) == text.encode("utf8")
    assert any(not piece.data.decode("utf8", "ignore") for piece in pieces)
    assert encode.tokenizer_sha256 == digest
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        binding.build_tokenizer_encoder(tokenizer_path, "0" * 64)


def _audit_density_encoder(text_tokens: int):
    """Synthetic byte-level pieces with the requested audit-corpus token density."""
    base_scalars = (1_925_493 - 1) // 4
    extra_tokens = text_tokens - (base_scalars + 1)
    split_rate = extra_tokens / base_scalars

    def encode(text: str):
        chars = list(text)
        emoji_count = sum(ch == "😀" for ch in chars)
        extra = round(emoji_count * split_rate)
        out = []
        seen_emoji = 0
        for i, ch in enumerate(chars):
            b = ch.encode("utf8")
            if ch == "😀" and seen_emoji < extra:
                out.extend((shared.Piece(i * 2, b[:3]), shared.Piece(i * 2 + 1, b[3:])))
                seen_emoji += 1
            else:
                out.append(shared.Piece(i, b))
        return out
    return encode


def test_byte_budget_is_selected_before_scores_and_rejects_1024_for_8k_density():
    # 1,925,493 B over 484,460 8K-like tokens (audit packet Errata 1 item 3).
    scalar_count = (1_925_493 - 1) // 4
    raw_text = "😀" * scalar_count + "a"
    doc = raw_text.encode("utf8")
    assert len(doc) == 1_925_493
    encode8 = _audit_density_encoder(484_460)
    token_sha = hashlib.sha256(b"synthetic 8k tokenizer").hexdigest()
    receipt = binding.derive_byte_budget_feasibility(
        [doc], {"8K": encode8}, {"8K": token_sha}, max_target_tokens=256, max_bytes=1024,
    )
    assert receipt["candidates_examined_descending"] > 1
    assert receipt["policy"]["max_bytes"] < 1024
    assert receipt["per_arm_p99"]["8K"]["p99_tokens_per_window"] <= 256
    assert receipt["quality_scores_used"] is False
    assert receipt["document_set_sha256"] == binding.document_set_sha256([doc])
    assert receipt["tokenizer_sha256"] == {"8K": token_sha}


def test_budget_gate_fails_closed_when_no_candidate_fits():
    encode = lambda text: [shared.Piece(i, bytes([b])) for i, b in enumerate(text.encode("utf8"))]
    with pytest.raises(ValueError, match="no candidate byte budget"):
        binding.derive_byte_budget_feasibility(
            ["€".encode("utf8")], {"dense": encode},
            {"dense": hashlib.sha256(b"synthetic").hexdigest()},
            max_target_tokens=2, max_bytes=3,
        )


def test_checkpoint_adapter_scores_fresh_synthetic_frozen_arm():
    import torch
    from dataclasses import asdict
    from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid
    from experiments.t64_quality.q16_score_checkpoint_v1 import validate_frozen_q16_arm_config

    torch.set_num_threads(1)
    torch.manual_seed(20261025)
    config = asdict(T64CSConfig(
        vocab_size=8192, d_model=512, n_heads=8, n_kv_heads=2, head_dim=64,
        max_seq_len=256, n_physical_layers=5, loops=1, shared_ffn_hidden=1536,
        use_moe=False, use_engram=False,
    ))
    config["head_rank"] = None
    config["head_tied_input"] = False
    validate_frozen_q16_arm_config(config, "A0'")
    model = T64CSHybrid(T64CSConfig(**config)).eval()
    scratch = Path("/Volumes/NVM/AI_Agent_Runtime/tmp/shared-byte-binding-tests")
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as temp_dir:
        path = Path(temp_dir) / "synthetic-a0-checkpoint.pt"
        torch.save({"arch": T64CSHybrid.arch_name, "arch_config": config,
                    "model_state_dict": model.state_dict(), "qat_enabled": False}, path)
        score = binding.build_checkpoint_scorer(path, "A0'")
        pieces = [shared.Piece(2, b"a"), shared.Piece(17, b"b")]
        first = score("8K", pieces)
        second = score("8K", pieces)
        assert len(first) == 2
        assert all(math.isfinite(nll) and nll >= 0 for nll in first)
        assert first == second  # Every callback starts at BOS/position zero with fresh model state.
        with pytest.raises(ValueError, match="outside the checkpoint vocabulary"):
            score("8K", [shared.Piece(8192, b"x")])
        with pytest.raises(ValueError, match="BOS/PAD"):
            score("8K", [shared.Piece(0, b"x")])
        with pytest.raises(ValueError, match="outside frozen Q16 compact trunk"):
            binding.build_checkpoint_scorer(path, "A2")


def test_cli_requires_explicit_documents_and_tokenizer_bindings():
    import subprocess

    result = subprocess.run(
        [sys.executable, "-m", "experiments.teacher_transfer_v1.shared_byte_binding"],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 2
    assert "--docs" in result.stderr
    assert "--tokenizer" in result.stderr


def test_cli_writes_feasibility_only_without_checkpoints():
    import subprocess
    from experiments.teacher_transfer_v1.shared_byte_bpb import PUBLIC_DOCS

    scratch = Path("/Volumes/NVM/AI_Agent_Runtime/tmp/shared-byte-binding-tests")
    scratch.mkdir(parents=True, exist_ok=True)
    tokenizer_path = ROOT / "experiments/t64_quality/tokenizer.json"
    digest = binding.sha256_file(tokenizer_path)
    with tempfile.TemporaryDirectory(dir=scratch) as temp_dir:
        temp = Path(temp_dir)
        docs_path = temp / "public-docs.json"
        docs_path.write_text(json.dumps(list(PUBLIC_DOCS[:3])), encoding="utf8")
        result = subprocess.run(
            [sys.executable, "-m", "experiments.teacher_transfer_v1.shared_byte_binding",
             "--docs", str(docs_path), "--tokenizer", f"PUBLIC={tokenizer_path}={digest}",
             "--max-bytes", "24", "--max-target-tokens", "256"],
            cwd=ROOT, capture_output=True, text=True, check=False,
        )
    assert result.returncode == 0, result.stderr
    receipt = json.loads(result.stdout)
    assert receipt["schema"] == "t64-shared-byte-feasibility-v1"
    assert receipt["quality_scores_used"] is False
    assert "scoring" not in receipt
