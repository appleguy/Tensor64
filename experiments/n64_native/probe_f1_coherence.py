#!/usr/bin/env python3
"""Deterministic greedy coherence probes for recovered F1 versus pinned Falcon."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

import mlx.core as mx
from mlx_lm import load as load_mlx_model
from mlx_lm.generate import generate_step
from transformers import AutoTokenizer

from f1_model import F1LM


PROMPT_LABEL_BYTES = 48
PROMPT_RECORD_FIXED_BYTES = 52


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_pack_prompts(pack: Path) -> tuple[list[dict[str, object]], set[int]]:
    with pack.open("rb") as f:
        header = f.read(256)
        if header[:8] != b"T64FHM01":
            raise ValueError("expected canonical Falcon T64FHM01 pack")
        fields = struct.unpack_from(">26I", header, 8)
        prompt_offset = fields[16]
        prompt_count = fields[17]
        eos_ids = {fields[18], fields[19]}
        max_prompt_tokens = fields[20]
        record_bytes = PROMPT_RECORD_FIXED_BYTES + 4 * max_prompt_tokens
        f.seek(prompt_offset)
        blob = f.read(prompt_count * record_bytes)

    prompts: list[dict[str, object]] = []
    for index in range(prompt_count):
        offset = index * record_bytes
        label = (
            blob[offset : offset + PROMPT_LABEL_BYTES]
            .split(b"\0", 1)[0]
            .decode("utf-8")
        )
        count = struct.unpack_from(">I", blob, offset + PROMPT_LABEL_BYTES)[0]
        if count > max_prompt_tokens:
            raise ValueError("pack prompt token count exceeds record capacity")
        ids = list(
            struct.unpack_from(
                f">{max_prompt_tokens}I",
                blob,
                offset + PROMPT_RECORD_FIXED_BYTES,
            )
        )[:count]
        prompts.append({"label": label, "token_ids": ids})
    return prompts, eos_ids


def greedy_f1(
    model: F1LM,
    prompt_ids: list[int],
    *,
    max_new: int,
    eos_ids: set[int],
) -> list[int]:
    sequence = list(prompt_ids)
    generated: list[int] = []
    for _ in range(max_new):
        logits = model(mx.array([sequence], dtype=mx.int32))
        next_token = int(mx.argmax(logits[0, -1, :]).item())
        generated.append(next_token)
        if next_token in eos_ids:
            break
        sequence.append(next_token)
    return generated


def greedy_falcon(
    model,
    prompt_ids: list[int],
    *,
    max_new: int,
    eos_ids: set[int],
) -> list[int]:
    generated: list[int] = []
    for token, _ in generate_step(
        mx.array(prompt_ids, dtype=mx.int32),
        model,
        max_tokens=max_new,
    ):
        token_id = int(token)
        generated.append(token_id)
        if token_id in eos_ids:
            break
    return generated


def decode_generated(tokenizer, token_ids: list[int], eos_ids: set[int]) -> str:
    return tokenizer.decode(
        [token for token in token_ids if token not in eos_ids],
        skip_special_tokens=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--f1-checkpoint", type=Path, required=True)
    parser.add_argument("--f1-summary", type=Path, required=True)
    parser.add_argument("--falcon-dir", type=Path, required=True)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-new", type=int, default=48)
    args = parser.parse_args()

    f1_checkpoint = args.f1_checkpoint.resolve()
    f1_summary_path = args.f1_summary.resolve()
    falcon_dir = args.falcon_dir.resolve()
    pack = args.pack.resolve()
    output = args.output.resolve()

    f1_summary = json.loads(f1_summary_path.read_text(encoding="utf-8"))
    if sha256(f1_checkpoint) != f1_summary["checkpoint_sha256"]:
        raise ValueError("F1 checkpoint differs from recovery summary")
    if f1_summary["quality_join_eligible"] is not False:
        raise ValueError("coherence probe expects topology-faithful F1 checkpoint")

    prompts, eos_ids = load_pack_prompts(pack)
    tokenizer = AutoTokenizer.from_pretrained(str(falcon_dir))

    f1 = F1LM()
    f1.load_weights(str(f1_checkpoint))
    mx.eval(f1.parameters())

    falcon, _ = load_mlx_model(str(falcon_dir), lazy=False)

    results = []
    for prompt in prompts:
        label = str(prompt["label"])
        prompt_ids = [int(token) for token in prompt["token_ids"]]
        f1_ids = greedy_f1(
            f1, prompt_ids, max_new=args.max_new, eos_ids=eos_ids
        )
        falcon_ids = greedy_falcon(
            falcon, prompt_ids, max_new=args.max_new, eos_ids=eos_ids
        )
        record = {
            "prompt": label,
            "prompt_token_ids": prompt_ids,
            "prompt_token_count": len(prompt_ids),
            "f1": {
                "generated_token_ids": f1_ids,
                "generated_token_count": len(f1_ids),
                "stopped_on_eos": bool(f1_ids and f1_ids[-1] in eos_ids),
                "text": decode_generated(tokenizer, f1_ids, eos_ids),
            },
            "falcon": {
                "generated_token_ids": falcon_ids,
                "generated_token_count": len(falcon_ids),
                "stopped_on_eos": bool(
                    falcon_ids and falcon_ids[-1] in eos_ids
                ),
                "text": decode_generated(tokenizer, falcon_ids, eos_ids),
            },
        }
        results.append(record)
        print(
            json.dumps(
                {
                    "prompt": label,
                    "f1": record["f1"]["text"],
                    "falcon": record["falcon"]["text"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

    document = {
        "artifact_kind": "tensor64_f1_coherence_probe",
        "schema_version": 1,
        "generation": {
            "method": "greedy_argmax",
            "max_new_tokens": args.max_new,
            "eos_token_ids": sorted(eos_ids),
        },
        "prompt_source": {
            "pack": str(pack),
            "pack_sha256": sha256(pack),
            "format": "T64FHM01 embedded prompt records",
        },
        "f1": {
            "checkpoint": str(f1_checkpoint),
            "checkpoint_sha256": f1_summary["checkpoint_sha256"],
            "experiment_id": f1_summary["experiment_id"],
            "training_tokens": f1_summary["training_tokens"],
            "fidelity": f1_summary["fidelity"],
            "quality_join_eligible": f1_summary["quality_join_eligible"],
            "generation_path": "full_prefix_recompute",
        },
        "falcon": {
            "source_dir": str(falcon_dir),
            "model_sha256": sha256(falcon_dir / "model.safetensors"),
            "generation_path": "mlx_lm_generate_step_cache",
        },
        "results": results,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"output": str(output), "prompts": len(results)}))


if __name__ == "__main__":
    main()
