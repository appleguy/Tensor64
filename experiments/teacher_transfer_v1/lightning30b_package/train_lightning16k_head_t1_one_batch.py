#!/usr/bin/env python3
"""One-batch T1 mechanics run: train only the Lightning-derived 16K output head.

This is deliberately bounded to a previously captured train-only document. It
checks that the frozen IQ4_XS final-state cache, student-token labels, exact-row
BF16 head initializer, and CUDA optimizer path compose correctly. It is not a
quality or generalization result and does not read raw text.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import subprocess
import time
from pathlib import Path

import torch
import torch.nn.functional as F


TEACHER_SHA = "66124946621252f10b951388001b2b7c233d494eacddc37369aae3ca84481505"
REQUEST_SHA = "06ba8bbd0affc36051c326114c837231c1ded82ae277e5007f0e3b9ff15b1a1e"
STATES_SHA = "95741a8479035fdc8b857c8231db20b87af05abd13671f5554d41f6d89bbe1af"
INITIALIZER_SHA = "4ff728d9afb7844247b720cbc756981dc25d6fd3cfe0904a8473f09fe80fdee9"
VOCAB = 16_384
HIDDEN = 2_688
MAX_VRAM_MIB = 21_504


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_u32(blob: bytes, offset: int) -> tuple[int, int]:
    if offset + 4 > len(blob):
        raise ValueError("truncated uint32 field")
    return struct.unpack_from("<I", blob, offset)[0], offset + 4


def read_sequence(blob: bytes, offset: int, id_limit: int) -> tuple[list[int], list[int], int]:
    count, offset = read_u32(blob, offset)
    if not 1 <= count <= 4096:
        raise ValueError(f"unexpected token count: {count}")
    end = offset + count * 8
    if end > len(blob):
        raise ValueError("truncated token sequence")
    ids: list[int] = []
    byte_ends: list[int] = []
    previous = 0
    for _ in range(count):
        token_id, byte_end = struct.unpack_from("<iI", blob, offset)
        offset += 8
        if token_id < 0 or token_id >= id_limit or byte_end <= previous:
            raise ValueError("invalid token ID or byte boundary")
        ids.append(token_id)
        byte_ends.append(byte_end)
        previous = byte_end
    return ids, byte_ends, offset


def read_request(path: Path) -> tuple[list[int], list[int]]:
    blob = path.read_bytes()
    if blob[:8] != b"T64ES001":
        raise ValueError("unexpected request magic")
    version, offset = read_u32(blob, 8)
    if version != 3:
        raise ValueError("expected request version 3")
    native_ids, native_ends, offset = read_sequence(blob, offset, 131_072)
    mapped_ids, mapped_ends, offset = read_sequence(blob, offset, 131_072)
    student_ids, student_ends, offset = read_sequence(blob, offset, VOCAB)
    hidden, offset = read_u32(blob, offset)
    if hidden != HIDDEN or mapped_ends != student_ends:
        raise ValueError("request student/mapped byte-boundary alignment or hidden width mismatch")
    expected_embeddings_bytes = len(student_ids) * HIDDEN * 4
    if len(blob) - offset != expected_embeddings_bytes:
        raise ValueError("request embedding payload length mismatch")
    if native_ends[-1] != student_ends[-1]:
        raise ValueError("native and student request byte lengths differ")
    return student_ids, student_ends


def read_student_states(path: Path, expected_ends: list[int]) -> torch.Tensor:
    blob = path.read_bytes()
    if blob[:8] != b"T64ST001":
        raise ValueError("unexpected state cache magic")
    hidden, offset = read_u32(blob, 8)
    sequences, offset = read_u32(blob, offset)
    if hidden != HIDDEN or sequences != 3:
        raise ValueError("state cache geometry mismatch")
    student_values: bytes | None = None
    student_ends: list[int] | None = None
    for sequence_index in range(sequences):
        count, offset = read_u32(blob, offset)
        expected_end = offset + count * (4 + HIDDEN * 4)
        if expected_end > len(blob):
            raise ValueError("truncated state sequence")
        ends: list[int] = []
        rows = bytearray(count * HIDDEN * 4) if sequence_index == 2 else None
        for row_index in range(count):
            byte_end, offset = read_u32(blob, offset)
            ends.append(byte_end)
            row_bytes = HIDDEN * 4
            if rows is None:
                offset += row_bytes
            else:
                rows[row_index * row_bytes : (row_index + 1) * row_bytes] = blob[offset : offset + row_bytes]
                offset += row_bytes
        if sequence_index == 2:
            student_ends, student_values = ends, bytes(rows or b"")
    if offset != len(blob) or student_ends != expected_ends or student_values is None:
        raise ValueError("state/request token alignment mismatch or trailing bytes")
    values = torch.frombuffer(bytearray(student_values), dtype=torch.float32)
    return values.reshape(len(expected_ends), HIDDEN).clone()


def read_bf16_head(path: Path) -> tuple[torch.Tensor, str]:
    blob = path.read_bytes()
    if len(blob) < 8:
        raise ValueError("truncated safetensors initializer")
    header_len = struct.unpack_from("<Q", blob, 0)[0]
    header_end = 8 + header_len
    header = json.loads(blob[8:header_end])
    metadata = header.get("__metadata__", {})
    if metadata.get("source_initializer_sha256") != INITIALIZER_SHA:
        raise ValueError("head shard metadata does not pin the original initializer")
    tensor = header.get("lm_head.weight")
    if not tensor or tensor.get("dtype") != "BF16" or tensor.get("shape") != [VOCAB, HIDDEN]:
        raise ValueError("initializer does not contain the pinned BF16 lm_head shape")
    start, end = tensor["data_offsets"]
    if end - start != VOCAB * HIDDEN * 2:
        raise ValueError("unexpected lm_head byte length")
    raw = blob[header_end + start : header_end + end]
    if len(raw) != VOCAB * HIDDEN * 2:
        raise ValueError("truncated lm_head tensor")
    weights = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(VOCAB, HIDDEN)
    return weights, hashlib.sha256(raw).hexdigest()


def nvidia_snapshot() -> list[dict[str, int]]:
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu,temperature.gpu", "--format=csv,noheader,nounits"],
        check=True,
        capture_output=True,
        text=True,
    )
    rows = []
    for line in result.stdout.splitlines():
        fields = [int(field.strip()) for field in line.split(",")]
        rows.append({"index": fields[0], "memory_used_mib": fields[1], "utilization_percent": fields[2], "temperature_c": fields[3]})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--request-receipt", type=Path, required=True)
    parser.add_argument("--states", type=Path, required=True)
    parser.add_argument("--initializer", type=Path, required=True)
    parser.add_argument("--initializer-receipt", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-path", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=False)
    args.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    if args.checkpoint_path.exists():
        raise FileExistsError(f"refusing to overwrite checkpoint: {args.checkpoint_path}")
    started = time.time()
    receipt_path = args.output_dir / "run.json"
    result: dict[str, object] = {
        "schema": "lightning16k-t1-head-one-batch-v1",
        "route": "HOST",
        "status": "failed",
        "device": args.device,
        "training_scope": "one train-only sample; one AdamW update; lm_head.weight only",
        "evaluation_used_for_training": False,
        "locked_data_used_for_training": False,
        "max_allowed_gpu_mib": MAX_VRAM_MIB,
        "started_unix": started,
        "trainer_source_sha256": sha256_file(Path(__file__).resolve()),
    }
    try:
        for path, expected, label in (
            (args.request, REQUEST_SHA, "request"),
            (args.states, STATES_SHA, "states"),
        ):
            actual = sha256_file(path)
            if actual != expected:
                raise ValueError(f"{label} SHA-256 mismatch: {actual}")
            result[f"{label}_sha256"] = actual
        initializer_receipt = json.loads(args.initializer_receipt.read_text(encoding="utf-8"))
        if initializer_receipt.get("source_initializer_sha256") != INITIALIZER_SHA:
            raise ValueError("head receipt does not pin the original vocab-swap initializer")
        initializer_file_sha = sha256_file(args.initializer)
        if initializer_receipt.get("extracted_head_file_sha256") != initializer_file_sha:
            raise ValueError("extracted head shard SHA mismatch")
        result["initializer_sha256"] = INITIALIZER_SHA
        result["initializer_head_file_sha256"] = initializer_file_sha
        request_receipt = json.loads(args.request_receipt.read_text(encoding="utf-8"))
        if request_receipt.get("request_sha256", "").lower() != REQUEST_SHA:
            raise ValueError("request receipt SHA mismatch")
        if request_receipt.get("raw_text_written") is not False or request_receipt.get("heldout_or_locked_training") is not False:
            raise ValueError("request receipt does not establish token-only train scope")
        if request_receipt.get("selected_sample_excluded_hmac") is not False:
            raise ValueError("selected sample matched an exclusion HMAC")

        token_ids, byte_ends = read_request(args.request)
        if len(token_ids) < 2:
            raise ValueError("need at least two student tokens for next-token CE")
        states = read_student_states(args.states, byte_ends)
        if not torch.isfinite(states).all() or torch.linalg.vector_norm(states) <= 0:
            raise ValueError("cached student states are non-finite or zero")

        initial_bf16, initial_head_sha = read_bf16_head(args.initializer)
        if initializer_receipt.get("lm_head_weight_bytes_sha256") != initial_head_sha:
            raise ValueError("extracted head tensor SHA mismatch")
        device = torch.device(args.device)
        if device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("a CUDA device is required")
        index = torch.cuda.current_device() if device.index is None else device.index
        if index != 0:
            raise RuntimeError("this bounded run is pinned to the first 4090 (cuda:0)")
        torch.manual_seed(1996)
        torch.cuda.set_device(index)
        baseline = nvidia_snapshot()
        torch.cuda.reset_peak_memory_stats(index)
        train_x = states[:-1].to(device=device, dtype=torch.float32, non_blocking=False)
        train_y = torch.tensor(token_ids[1:], dtype=torch.long, device=device)
        head = torch.nn.Parameter(initial_bf16.to(device=device, dtype=torch.float32).contiguous())
        del initial_bf16
        optimizer = torch.optim.AdamW([head], lr=args.learning_rate, weight_decay=0.0)
        torch.cuda.synchronize(index)

        initial_loss = F.cross_entropy(train_x @ head.t(), train_y)
        if not torch.isfinite(initial_loss):
            raise ValueError("initial CE loss is non-finite")
        initial_loss.backward()
        if head.grad is None or not torch.isfinite(head.grad).all():
            raise ValueError("output-head gradient is missing or non-finite")
        grad_norm = torch.linalg.vector_norm(head.grad)
        if not torch.isfinite(grad_norm) or grad_norm.item() <= 0:
            raise ValueError("output-head gradient norm is invalid")
        before = head.detach().clone()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize(index)
        updated_loss = F.cross_entropy(train_x @ head.t(), train_y)
        if not torch.isfinite(updated_loss) or torch.equal(before, head.detach()):
            raise ValueError("output-head update is non-finite or had no effect")

        max_allocated = int(torch.cuda.max_memory_allocated(index) / (1024 * 1024))
        max_reserved = int(torch.cuda.max_memory_reserved(index) / (1024 * 1024))
        peak_mib = max(max_allocated, max_reserved)
        if peak_mib > MAX_VRAM_MIB:
            raise RuntimeError(f"PyTorch CUDA peak {peak_mib} MiB exceeded {MAX_VRAM_MIB} MiB")
        nvidia_during = nvidia_snapshot()

        checkpoint = args.checkpoint_path
        torch.save(
            {
                "lm_head_weight_fp32": head.detach().cpu().contiguous(),
                "metadata": {
                    "schema": "lightning16k-t1-head-one-batch-v1",
                    "initializer_sha256": INITIALIZER_SHA,
                    "initializer_head_tensor_sha256": initial_head_sha,
                    "teacher_quant_sha256": TEACHER_SHA,
                    "request_sha256": REQUEST_SHA,
                    "states_sha256": STATES_SHA,
                    "training_scope": "one train-only sample; one AdamW update; output head only",
                },
            },
            checkpoint,
        )
        result.update(
            {
                "status": "pass",
                "teacher_quant": "Nemotron-3.5-Lightning-30B-A3B-Base i1-IQ4_XS",
                "teacher_quant_sha256": TEACHER_SHA,
                "initializer_head_tensor_sha256": initial_head_sha,
                "training_examples": len(token_ids) - 1,
                "student_tokens": len(token_ids),
                "shared_byte_boundaries": int(request_receipt["shared_byte_boundaries"]),
                "student_unaligned_boundaries": int(request_receipt["student_unaligned_boundaries"]),
                "train_only_sample_ordinal_private": int(request_receipt["selected_train_document_ordinal_private"]),
                "learning_rate": args.learning_rate,
                "optimizer": "AdamW",
                "steps": 1,
                "initial_train_batch_ce": float(initial_loss.detach().item()),
                "post_update_train_batch_ce": float(updated_loss.detach().item()),
                "gradient_l2_norm": float(grad_norm.detach().item()),
                "max_abs_weight_update": float((head.detach() - before).abs().max().item()),
                "gpu_name": torch.cuda.get_device_name(index),
                "gpu_torch_peak_allocated_mib": max_allocated,
                "gpu_torch_peak_reserved_mib": max_reserved,
                "gpu_nvidia_smi_before": baseline,
                "gpu_nvidia_smi_after_step": nvidia_during,
                "torch_version": torch.__version__,
                "cuda_runtime_version": torch.version.cuda,
                "checkpoint": str(checkpoint),
                "checkpoint_sha256": sha256_file(checkpoint),
                "checkpoint_bytes": checkpoint.stat().st_size,
                "result_limitation": "single-batch mechanics only; no held-out quality or generalization claim",
            }
        )
    except Exception as exc:
        result["failure"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        result["finished_unix"] = time.time()
        result["elapsed_seconds"] = result["finished_unix"] - started
        receipt_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
