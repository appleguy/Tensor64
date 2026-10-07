#!/usr/bin/env python3
"""Diagnose recovered F1 whitespace collapse at hidden-state and output-head boundaries."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

import mlx.core as mx
import numpy as np
from transformers import AutoTokenizer

from f1_model import F1LM
from f1_transfer import SOURCE_LM_HEAD_MULTIPLIER


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_prompts(pack: Path) -> list[dict[str, object]]:
    with pack.open("rb") as f:
        header = f.read(256)
        if header[:8] != b"T64FHM01":
            raise ValueError("expected T64FHM01 pack")
        fields = struct.unpack_from(">26I", header, 8)
        prompt_offset, count, max_tokens = fields[16], fields[17], fields[20]
        record_bytes = 52 + 4 * max_tokens
        f.seek(prompt_offset)
        blob = f.read(count * record_bytes)
    out = []
    for i in range(count):
        o = i * record_bytes
        label = blob[o:o+48].split(b"\0", 1)[0].decode("utf-8")
        n = struct.unpack_from(">I", blob, o+48)[0]
        ids = list(struct.unpack_from(f">{max_tokens}I", blob, o+52))[:n]
        out.append({"label": label, "token_ids": ids})
    return out


def final_hidden(model: F1LM, ids: list[int]) -> mx.array:
    x = model.embedding(mx.array([ids], dtype=mx.int32))
    for layer in model.layers:
        x = layer(x)
    return model.final_norm(x)[0, -1, :]


def topk(logits: mx.array, tokenizer, *, k: int = 10) -> list[dict[str, object]]:
    values = np.asarray(logits.astype(mx.float32))
    ids = np.argpartition(values, -k)[-k:]
    ids = ids[np.argsort(values[ids])[::-1]]
    return [
        {
            "token_id": int(token),
            "logit": float(values[token]),
            "text": tokenizer.decode([int(token)], skip_special_tokens=False),
        }
        for token in ids
    ]


def cosine_matrix(rows: list[np.ndarray]) -> list[list[float]]:
    x = np.stack(rows).astype(np.float64)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    x = x / np.maximum(norms, 1e-30)
    return (x @ x.T).tolist()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--recovered-checkpoint", type=Path, required=True)
    ap.add_argument("--init-checkpoint", type=Path, required=True)
    ap.add_argument("--falcon-dir", type=Path, required=True)
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    recovered_path = args.recovered_checkpoint.resolve()
    init_path = args.init_checkpoint.resolve()
    falcon_dir = args.falcon_dir.resolve()
    pack = args.pack.resolve()
    tokenizer = AutoTokenizer.from_pretrained(str(falcon_dir))
    prompts = load_prompts(pack)

    recovered = F1LM()
    recovered.load_weights(str(recovered_path))
    mx.eval(recovered.parameters())
    init = F1LM()
    init.load_weights(str(init_path))
    mx.eval(init.parameters())

    source = mx.load(str(falcon_dir / "model.safetensors"))
    full_head = (
        source["model.embed_tokens.weight"].astype(mx.float32)
        * SOURCE_LM_HEAD_MULTIPLIER
    )
    mx.eval(full_head)

    hidden_rows: list[np.ndarray] = []
    init_hidden_rows: list[np.ndarray] = []
    records = []
    for prompt in prompts:
        ids = [int(x) for x in prompt["token_ids"]]
        hidden = final_hidden(recovered, ids)
        init_hidden = final_hidden(init, ids)
        mx.eval(hidden, init_hidden)
        hidden_rows.append(np.asarray(hidden.astype(mx.float32)))
        init_hidden_rows.append(np.asarray(init_hidden.astype(mx.float32)))

        recovered_logits = recovered.head_v(recovered.head_u(hidden))
        frozen_svd_logits = init.head_v(init.head_u(hidden))
        full_head_logits = mx.matmul(full_head, hidden)
        init_full_head_logits = mx.matmul(full_head, init_hidden)
        mx.eval(
            recovered_logits,
            frozen_svd_logits,
            full_head_logits,
            init_full_head_logits,
        )

        rec_top = topk(recovered_logits, tokenizer)
        svd_top = topk(frozen_svd_logits, tokenizer)
        full_top = topk(full_head_logits, tokenizer)
        init_full_top = topk(init_full_head_logits, tokenizer)
        hidden_cosine_init_to_recovered = float(
            mx.sum(hidden * init_hidden).item()
            / (
                float(mx.linalg.norm(hidden).item())
                * float(mx.linalg.norm(init_hidden).item())
            )
        )
        records.append({
            "prompt": prompt["label"],
            "prompt_token_ids": ids,
            "hidden": {
                "l2": float(mx.linalg.norm(hidden).item()),
                "mean": float(mx.mean(hidden).item()),
                "std": float(mx.std(hidden).item()),
                "cosine_to_transferred_init": hidden_cosine_init_to_recovered,
            },
            "transferred_init_hidden": {
                "l2": float(mx.linalg.norm(init_hidden).item()),
                "mean": float(mx.mean(init_hidden).item()),
                "std": float(mx.std(init_hidden).item()),
            },
            "recovered_rank128_head": {
                "top10": rec_top,
                "token731_logit": float(recovered_logits[731].item()),
            },
            "frozen_svd_rank128_head_on_recovered_hidden": {
                "top10": svd_top,
                "token731_logit": float(frozen_svd_logits[731].item()),
            },
            "full_falcon_head_on_recovered_hidden": {
                "top10": full_top,
                "token731_logit": float(full_head_logits[731].item()),
            },
            "full_falcon_head_on_transferred_init_hidden": {
                "top10": init_full_top,
                "token731_logit": float(init_full_head_logits[731].item()),
            },
        })

    document = {
        "artifact_kind": "tensor64_f1_collapse_diagnostic",
        "schema_version": 1,
        "recovered_checkpoint_sha256": sha256(recovered_path),
        "init_checkpoint_sha256": sha256(init_path),
        "falcon_model_sha256": sha256(falcon_dir / "model.safetensors"),
        "pack_sha256": sha256(pack),
        "hidden_cosine_similarity": cosine_matrix(hidden_rows),
        "transferred_init_hidden_cosine_similarity": cosine_matrix(init_hidden_rows),
        "results": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    for record in records:
        print(json.dumps({
            "prompt": record["prompt"],
            "hidden": record["hidden"],
            "recovered_top3": record["recovered_rank128_head"]["top10"][:3],
            "frozen_svd_top3": record["frozen_svd_rank128_head_on_recovered_hidden"]["top10"][:3],
            "full_head_top3": record["full_falcon_head_on_recovered_hidden"]["top10"][:3],
        }, ensure_ascii=False), flush=True)
    print("hidden_cosine_similarity", json.dumps(document["hidden_cosine_similarity"]))


if __name__ == "__main__":
    main()
