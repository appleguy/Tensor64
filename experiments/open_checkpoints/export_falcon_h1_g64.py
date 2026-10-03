#!/usr/bin/env python3
"""Export the group-64 INT4 MLX checkpoint of Falcon-H1-Tiny-90M-Instruct for the N64.

Pack format T64FHM01 (big-endian). Same slab/block layout as the SmolLM2 pack
(T64SMF03, see export_smol_full_g64.pack_slab), plus a small FP32 parameter region:
  header (256 B) | tensor directory | params | token table | prompts | slab data
Tensor order: embedding (tied head), then per layer: in_proj, q, k, v, o, out_proj,
gate, up, down. Rows are padded to a multiple of 32 (zero codes, zero scale/bias).
Per-layer FP32 params (5576 floats): input_layernorm[512], pre_ff_layernorm[512],
conv_w[896][4], conv_b[896], dt_bias[24], A[24] (= -exp(A_log)), D[24]; then the final
norm[512] after the last layer. The embedding multiplier is already folded into the
MLX checkpoint's embedding; the other muP multipliers are 1.0 for this model (checked).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np

from export_smol_full_g64 import Checkpoint, align, bf16_to_f32, build_token_table, pack_slab, GROUP

HF_REPO = "tiiuae/Falcon-H1-Tiny-90M-Instruct"
HF_REVISION = "e6389502a0b12cd8da894b395ba5bf7436873b16"
HEADER_BYTES = 256
DIR_ENTRY = 32
PROMPT_RECORD = 48 + 4 + 4 * 64
MAX_PROMPT_TOKENS = 64
SLAB_ROWS_MAX = 1696
EMBED_SLAB_ROWS = 1024
PROMPTS = [
    "In 1945 Japan",
    "What is gravity?",
    "Write a haiku about the sea.",
    "Name three primary colors.",
]
LAYER_MATS = [
    "mamba.in_proj", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
    "self_attn.o_proj", "mamba.out_proj", "feed_forward.gate_proj",
    "feed_forward.up_proj", "feed_forward.down_proj",
]


def build_prompts(hf_dir: Path) -> tuple[bytes, list[dict]]:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(hf_dir))
    out, meta = bytearray(), []
    for text in PROMPTS:
        msgs = [{"role": "user", "content": text}]
        rendered = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        ids = tok.encode(rendered, add_special_tokens=False)
        if len(ids) > MAX_PROMPT_TOKENS:
            raise ValueError(f"prompt too long: {text!r} {len(ids)}")
        label = text.encode()[:47].ljust(48, b"\0")
        rec = label + struct.pack(">I", len(ids)) + b"".join(
            struct.pack(">I", i) for i in ids + [0] * (MAX_PROMPT_TOKENS - len(ids)))
        assert len(rec) == PROMPT_RECORD
        out.extend(rec)
        meta.append({"text": text, "token_ids": ids, "rendered": rendered})
    return bytes(out), meta


def pad_rows(codes, sc, bi):
    rows = codes.shape[0]
    pad = (-rows) % 32
    if pad:
        codes = np.concatenate([codes, np.zeros((pad, codes.shape[1]), codes.dtype)])
        sc = np.concatenate([sc, np.zeros((pad, sc.shape[1]), sc.dtype)])
        bi = np.concatenate([bi, np.zeros((pad, bi.shape[1]), bi.dtype)])
    return codes, sc, bi


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True, help="MLX g64 INT4 checkpoint dir")
    ap.add_argument("--hf-dir", type=Path, required=True, help="original HF dir (tokenizer, chat template)")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    ckpt_path = (args.model_dir / "model.safetensors").resolve()
    h = hashlib.sha256(ckpt_path.read_bytes())
    ck = Checkpoint(ckpt_path)
    cfg = json.loads((args.hf_dir / "config.json").read_text())
    for key in ("attention_in_multiplier", "attention_out_multiplier", "key_multiplier",
                "ssm_in_multiplier", "ssm_out_multiplier"):
        assert cfg[key] == 1.0, key
    assert cfg["mlp_multipliers"] == [1.0, 1.0] and cfg["ssm_multipliers"] == [1.0] * 5
    assert not cfg["mamba_rms_norm"] and cfg["mamba_n_groups"] == 1
    vocab, hidden, layers = cfg["vocab_size"], cfg["hidden_size"], cfg["num_hidden_layers"]
    assert (vocab, hidden, layers) == (32768, 512, 24)
    d_ssm, heads, hd_ssm = cfg["mamba_d_ssm"], cfg["mamba_n_heads"], cfg["mamba_d_head"]
    d_state, conv_k = cfg["mamba_d_state"], cfg["mamba_d_conv"]
    assert d_ssm == heads * hd_ssm == 768 and d_state == 64 and conv_k == 4

    names = ["model.embed_tokens"] + [f"model.layers.{L}.{m}" for L in range(layers) for m in LAYER_MATS]

    # FP32 parameters
    params = bytearray()

    def put(arr):
        params.extend(np.asarray(arr, dtype=np.float32).astype(">f4").tobytes())

    for L in range(layers):
        p = f"model.layers.{L}."
        put(bf16_to_f32(ck.tensor(p + "input_layernorm.weight", "BF16", "<u2")))
        put(bf16_to_f32(ck.tensor(p + "pre_ff_layernorm.weight", "BF16", "<u2")))
        cw = bf16_to_f32(ck.tensor(p + "mamba.conv1d.weight", "BF16", "<u2"))  # [896, 4, 1]
        assert cw.shape == (896, conv_k, 1)
        put(cw[:, :, 0])
        put(bf16_to_f32(ck.tensor(p + "mamba.conv1d.bias", "BF16", "<u2")))
        put(bf16_to_f32(ck.tensor(p + "mamba.dt_bias", "BF16", "<u2")))
        put(-np.exp(bf16_to_f32(ck.tensor(p + "mamba.A_log", "BF16", "<u2")).astype(np.float32)))
        put(bf16_to_f32(ck.tensor(p + "mamba.D", "BF16", "<u2")))
    put(bf16_to_f32(ck.tensor("model.final_layernorm.weight", "BF16", "<u2")))
    assert len(params) == (layers * 5576 + 512) * 4

    tok_table = build_token_table(args.hf_dir / "tokenizer.json", vocab)
    prompts, prompt_meta = build_prompts(args.hf_dir)

    dir_off = HEADER_BYTES
    params_off = align(dir_off + len(names) * DIR_ENTRY)
    tok_off = align(params_off + len(params))
    prompt_off = align(tok_off + len(tok_table))
    data_off = align(prompt_off + len(prompts))

    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    entries = []
    with out.open("wb") as f:
        f.seek(data_off)
        for name in names:
            codes, sc, bi = ck.qmatrix(name)
            true_rows, cols = codes.shape
            codes, sc, bi = pad_rows(codes, sc, bi)
            rows = codes.shape[0]
            slab = EMBED_SLAB_ROWS if rows > SLAB_ROWS_MAX else rows
            if rows % slab or slab % 32 or cols % GROUP:
                raise ValueError(f"{name}: bad shape {codes.shape}")
            off = align(f.tell(), 16)
            f.seek(off)
            groups = cols // GROUP
            slab_bytes = slab * groups * 32 + slab * groups * 4
            for s in range(rows // slab):
                blob = pack_slab(codes[s * slab:(s + 1) * slab], sc[s * slab:(s + 1) * slab],
                                 bi[s * slab:(s + 1) * slab])
                assert len(blob) == slab_bytes
                f.write(blob)
            entries.append((rows, cols, slab, rows // slab, off, slab_bytes, slab * groups * 32, true_rows))
            print(f"{name}: {true_rows}({rows})x{cols} slab={slab} off={off}", flush=True)
        total = f.tell()
        f.seek(dir_off)
        for e in entries:
            f.write(struct.pack(">8I", *e))
        f.seek(params_off); f.write(params)
        f.seek(tok_off); f.write(tok_table)
        f.seek(prompt_off); f.write(prompts)
        header = bytearray(HEADER_BYTES)
        header[0:8] = b"T64FHM01"
        fields = [1, total, vocab, hidden, layers, cfg["intermediate_size"],
                  cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"], GROUP,
                  SLAB_ROWS_MAX, dir_off, len(names), params_off, tok_off, len(tok_table),
                  prompt_off, len(PROMPTS), 11, 228, MAX_PROMPT_TOKENS,
                  d_ssm, heads, hd_ssm, d_state, conv_k]
        struct.pack_into(">26I", header, 8, *fields)
        struct.pack_into(">ff", header, 8 + 26 * 4, float(cfg["rope_theta"]), float(cfg["rms_norm_eps"]))
        header[160:192] = h.digest()
        f.seek(0); f.write(header)
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    manifest = {"format": "T64FHM01 v1", "hf_repo": HF_REPO, "hf_revision": HF_REVISION,
                "mlx_checkpoint_sha256": h.hexdigest(), "pack_bytes": total, "pack_sha256": sha,
                "prompts": prompt_meta,
                "offsets": {"dir": dir_off, "params": params_off, "tokens": tok_off,
                            "prompts": prompt_off, "data": data_off}}
    out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=1))
    print("wrote", out, total, sha)


if __name__ == "__main__":
    main()
