#!/usr/bin/env python3
"""Check SmolLM2 logits and samples after dequantizing the N64 INT4 pack on Mac.

This is a quality/parity check only: the reconstructed weights run as BF16 on
MLX Metal, so its throughput must not be presented as N64 INT4 performance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler


MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
PACK_HEADER = struct.Struct(">8sIIQ10I")
PACK_RECORD = struct.Struct(">64sII4I4I32s24s")
PACK_MAGIC = b"T64SMLI4"
DTYPE_INT4_ROW_FP32_SCALE = 1
DTYPE_FP32 = 2


def read_pack(pack_path: Path) -> tuple[dict, dict[str, np.ndarray]]:
    tensors = {}
    with pack_path.open("rb") as source:
        header = PACK_HEADER.unpack(source.read(PACK_HEADER.size))
        magic, version, index_bytes, total_bytes = header[:4]
        count = header[4]
        if magic != PACK_MAGIC or version != 1 or total_bytes != pack_path.stat().st_size:
            raise ValueError("unexpected pack magic, version, or file size")
        records = []
        for _ in range(count):
            item = PACK_RECORD.unpack(source.read(PACK_RECORD.size))
            name = item[0].split(b"\0", 1)[0].decode("ascii")
            dtype, rank = item[1:3]
            dims = tuple(d for d in item[3:7][:rank])
            data_offset, data_bytes, scale_offset, scale_bytes = item[7:11]
            records.append((name, dtype, dims, data_offset, data_bytes, scale_offset, scale_bytes))
        if index_bytes < PACK_HEADER.size + count * PACK_RECORD.size:
            raise ValueError("index overlaps the pack header")
        for name, dtype, shape, data_offset, data_bytes, scale_offset, scale_bytes in records:
            if name in tensors or data_offset + data_bytes > total_bytes:
                raise ValueError(f"invalid or duplicate tensor record {name}")
            source.seek(data_offset)
            data = source.read(data_bytes)
            if len(data) != data_bytes:
                raise ValueError(f"truncated data for {name}")
            if dtype == DTYPE_INT4_ROW_FP32_SCALE:
                rows, columns = shape
                if columns % 2 or data_bytes != rows * columns // 2 or scale_bytes != rows * 4:
                    raise ValueError(f"invalid INT4 tensor shape or byte count: {name}")
                packed = np.frombuffer(data, dtype=np.uint8).reshape(rows, columns // 2)
                codes = np.empty((rows, columns), dtype=np.int8)
                low = packed & 0x0F
                high = packed >> 4
                low_signed = low.astype(np.int8)
                high_signed = high.astype(np.int8)
                low_signed[low >= 8] -= 16
                high_signed[high >= 8] -= 16
                codes[:, 0::2] = low_signed
                codes[:, 1::2] = high_signed
                source.seek(scale_offset)
                scales = np.frombuffer(source.read(scale_bytes), dtype=">f4").astype(np.float32)
                if len(scales) != rows or not np.isfinite(scales).all() or np.any(scales <= 0):
                    raise ValueError(f"invalid scales for {name}")
                values = codes.astype(np.float32) * scales[:, None]
            elif dtype == DTYPE_FP32:
                if len(shape) != 1 or data_bytes != shape[0] * 4 or scale_offset or scale_bytes:
                    raise ValueError(f"invalid FP32 tensor record: {name}")
                values = np.frombuffer(data, dtype=">f4").astype(np.float32)
            else:
                raise ValueError(f"unsupported dtype {dtype} for {name}")
            tensors[name] = values.reshape(shape)
        return {"header": header, "record_count": count}, tensors


def logits_for(model, tokenizer, user_message: str) -> np.ndarray:
    prompt_ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_message}],
        tokenize=True,
        add_generation_prompt=True,
    )
    input_ids = mx.array([[int(token) for token in prompt_ids]])
    logits = model(input_ids)
    mx.eval(logits)
    return np.asarray(logits[0, -1, :].astype(mx.float32))


def log_softmax(values: np.ndarray) -> np.ndarray:
    maximum = float(np.max(values))
    shifted = values.astype(np.float64) - maximum
    return shifted - math.log(float(np.exp(shifted).sum()))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--prompt-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--max-context", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--sample-seed", type=int, default=6400)
    parser.add_argument("--seed-offset", type=int, default=42)
    args = parser.parse_args()

    model_dir = args.model_dir.expanduser().resolve()
    pack_path = args.pack.expanduser().resolve()
    prompt_path = args.prompt_file.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    summary_path = args.summary.expanduser().resolve()
    if output_path.exists() or summary_path.exists():
        raise FileExistsError("refusing to overwrite an existing evaluation output")
    if args.max_new_tokens < 1 or args.max_context <= args.max_new_tokens:
        raise ValueError("max-context must be larger than max-new-tokens")

    prompt_bytes = prompt_path.read_bytes()
    prompts = [json.loads(line) for line in prompt_bytes.decode("utf-8").splitlines() if line.strip()]
    if not prompts:
        raise ValueError("prompt set is empty")
    checkpoint_sha = sha256(model_dir / "model.safetensors")
    pack_sha = sha256(pack_path)
    model, tokenizer = load(str(model_dir), lazy=False)
    base_logits = {}
    for item in prompts:
        base_logits[item["id"]] = logits_for(model, tokenizer, item["user_message"])

    pack_info, packed_weights = read_pack(pack_path)
    source_weights = model.parameters()
    from mlx.utils import tree_flatten

    flat_weights = tree_flatten(source_weights)
    if set(name for name, _ in flat_weights) != set(packed_weights):
        missing = set(name for name, _ in flat_weights) - set(packed_weights)
        extra = set(packed_weights) - set(name for name, _ in flat_weights)
        raise ValueError(f"model/pack keys differ; missing={sorted(missing)[:3]}, extra={sorted(extra)[:3]}")
    replacement_weights = [
        (name, mx.array(packed_weights[name], dtype=mx.bfloat16))
        for name, _ in flat_weights
    ]
    model.load_weights(replacement_weights, strict=True)
    mx.eval(model.parameters())

    parity = []
    for item in prompts:
        candidate = logits_for(model, tokenizer, item["user_message"])
        reference = base_logits[item["id"]]
        reference_logp = log_softmax(reference)
        candidate_logp = log_softmax(candidate)
        reference_prob = np.exp(reference_logp)
        parity.append(
            {
                "prompt_id": item["id"],
                "reference_top1": int(np.argmax(reference)),
                "int4_top1": int(np.argmax(candidate)),
                "top1_match": int(np.argmax(reference)) == int(np.argmax(candidate)),
                "max_abs_logit_error": float(np.max(np.abs(candidate - reference))),
                "mean_abs_logit_error": float(np.mean(np.abs(candidate - reference))),
                "kl_reference_to_int4": float(np.sum(reference_prob * (reference_logp - candidate_logp))),
            }
        )

    sampler = make_sampler(temp=args.temperature, top_k=args.top_k)
    records = []
    for prompt_index, item in enumerate(prompts):
        seed = args.sample_seed + args.seed_offset * 100 + prompt_index
        mx.random.seed(seed)
        prompt_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": item["user_message"]}],
            tokenize=True,
            add_generation_prompt=True,
        )
        responses = list(
            stream_generate(
                model,
                tokenizer,
                [int(token) for token in prompt_ids],
                max_tokens=args.max_new_tokens,
                sampler=sampler,
                max_kv_size=args.max_context,
            )
        )
        continuation = "".join(response.text for response in responses)
        final_response = responses[-1] if responses else None
        records.append(
            {
                "model_id": MODEL_ID,
                "model_revision": REVISION,
                "checkpoint_sha256": checkpoint_sha,
                "pack_sha256": pack_sha,
                "prompt_set_sha256": hashlib.sha256(prompt_bytes).hexdigest(),
                "prompt_id": item["id"],
                "prompt": item["text"],
                "user_message": item["user_message"],
                "chat_template_applied": True,
                "generated_tokens": len(responses),
                "generated_token_ids": [
                    int(response.token.item())
                    if hasattr(response.token, "item")
                    else int(response.token)
                    for response in responses
                ],
                "continuation": continuation,
                "sample_seed": seed,
                "decode": {"temperature": args.temperature, "top_k": args.top_k},
                "host_generation_tokens_per_second": (
                    getattr(final_response, "generation_tps", None)
                    if final_response is not None
                    else None
                ),
                "host_peak_memory_gb": (
                    getattr(final_response, "peak_memory", None)
                    if final_response is not None
                    else None
                ),
                "note": "quality diagnostic only; dequantized pack weights run as BF16 on MLX Metal",
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as destination:
        for record in records:
            destination.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    summary = {
        "model_id": MODEL_ID,
        "revision": REVISION,
        "checkpoint_sha256": checkpoint_sha,
        "pack_sha256": pack_sha,
        "pack_bytes": pack_path.stat().st_size,
        "prompt_set_sha256": hashlib.sha256(prompt_bytes).hexdigest(),
        "pack_header": {
            "magic": pack_info["header"][0].decode("ascii"),
            "version": pack_info["header"][1],
            "index_bytes": pack_info["header"][2],
            "file_bytes": pack_info["header"][3],
            "model_fields": list(pack_info["header"][4:]),
        },
        "samples": len(records),
        "generation": "quality sample speed is dequantized BF16 on MLX Metal; not N64 INT4 timing",
        "logit_parity": {
            "prompts": parity,
            "top1_matches": sum(int(item["top1_match"]) for item in parity),
            "top1_total": len(parity),
            "max_abs_logit_error": max(item["max_abs_logit_error"] for item in parity),
            "mean_abs_logit_error": float(np.mean([item["mean_abs_logit_error"] for item in parity])),
            "mean_kl_reference_to_int4": float(np.mean([item["kl_reference_to_int4"] for item in parity])),
        },
        "outputs_path": str(output_path),
        "outputs_sha256": sha256(output_path),
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
