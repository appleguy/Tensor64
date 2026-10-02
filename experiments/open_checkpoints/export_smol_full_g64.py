#!/usr/bin/env python3
"""Export the full pinned SmolLM2-135M-Instruct group-64 INT4 model for the N64.

Pack format T64SMF03 (all integers big-endian; norm vectors are FP32 big-endian):
  header (256 B) | tensor directory | norms | token table | prompts | slab data
Every projection matrix is stored as row slabs of at most SLAB_ROWS rows. Each slab is
  [codes: groups x slab_rows x 32 B, unsigned 4-bit codes, rows-in-lanes block layout (see pack_slab)]
  [meta : groups x slab_rows x u32 = (scale_bf16 << 16) | bias_bf16]
Weights are the official MLX group-64 affine INT4 checkpoint values, unmodified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import struct
from pathlib import Path

import numpy as np

MODEL_REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
CHECKPOINT_SHA256 = "01de5770f19a17f31283094994368e6a4d7c9e898dc703b2ba6e719afd2a34e4"
GROUP = 64
SLAB_ROWS = 1536
HEADER_BYTES = 256
DIR_ENTRY = 32
PROMPT_RECORD = 48 + 4 + 4 * 64
MAX_PROMPT_TOKENS = 64
PROMPTS = [
    "In 1945 Japan",
    "What is gravity?",
    "Write a haiku about the sea.",
    "Name three primary colors.",
]
LAYER_MATS = [
    ("self_attn.q_proj", 576), ("self_attn.k_proj", 192), ("self_attn.v_proj", 192),
    ("self_attn.o_proj", 576), ("mlp.gate_proj", 1536), ("mlp.up_proj", 1536),
    ("mlp.down_proj", 576),
]


def align(v: int, b: int = 64) -> int:
    return (v + b - 1) // b * b


def bf16_to_f32(a: np.ndarray) -> np.ndarray:
    return (a.astype(np.uint32) << 16).view("<f4").copy()


class Checkpoint:
    def __init__(self, path: Path):
        self.f = path.open("rb")
        n = struct.unpack("<Q", self.f.read(8))[0]
        self.index = json.loads(self.f.read(n))
        self.start = 8 + n
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)

    def tensor(self, name: str, dtype: str, np_dtype: str) -> np.ndarray:
        info = self.index[name]
        if info["dtype"] != dtype:
            raise ValueError(f"{name}: dtype {info['dtype']} != {dtype}")
        s, e = info["data_offsets"]
        a = np.frombuffer(self.mm, dtype=np_dtype, count=(e - s) // np.dtype(np_dtype).itemsize,
                          offset=self.start + s)
        return a.reshape(info["shape"]).copy()

    def qmatrix(self, name: str):
        w = self.tensor(name + ".weight", "U32", "<u4")
        rows, words = w.shape
        cols = words * 8
        codes = np.empty((rows, cols), dtype=np.uint8)
        for nib in range(8):
            codes[:, nib::8] = ((w >> (4 * nib)) & 0xF).astype(np.uint8)
        sc = self.tensor(name + ".scales", "BF16", "<u2")
        bi = self.tensor(name + ".biases", "BF16", "<u2")
        if sc.shape != (rows, cols // GROUP) or bi.shape != sc.shape:
            raise ValueError(f"{name}: unexpected metadata shape")
        return codes, sc, bi


def pack_slab(codes: np.ndarray, sc: np.ndarray, bi: np.ndarray) -> bytes:
    """Rows-in-lanes block layout for the vectorized RSP kernel (T64SMF03).

    Per group, per 8-row block: 16 vectors of 8 big-endian u16 lanes. Lane r of vector j
    packs the unsigned 4-bit codes of columns 4j..4j+3 of row r (column 4j+k at bits 4k).
    """
    rows, cols = codes.shape
    groups = cols // GROUP
    g = codes.astype(np.uint16).reshape(rows // 8, 8, groups, 16, 4)  # blk, lane, grp, j, k
    words = g[..., 0] | (g[..., 1] << 4) | (g[..., 2] << 8) | (g[..., 3] << 12)
    code_bytes = words.transpose(2, 0, 3, 1).astype(">u2").tobytes()   # grp, blk, j, lane
    # metadata is group-major: u32[group][row] = (scale_bf16 << 16) | bias_bf16
    meta = ((sc.astype(np.uint32) << 16) | bi.astype(np.uint32)).T.astype(">u4")
    return code_bytes + meta.tobytes()


def byte_decoder() -> dict[str, int]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 256))
    cs = bs.copy()
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def build_token_table(tok_json: Path, vocab: int) -> bytes:
    doc = json.loads(tok_json.read_text())
    by_id: list[bytes | None] = [None] * vocab
    dec = byte_decoder()
    for token, tid in doc["model"]["vocab"].items():
        by_id[tid] = bytes(dec[c] for c in token)
    for item in doc.get("added_tokens", []):
        by_id[item["id"]] = b""  # specials are not displayed
    if any(t is None for t in by_id):
        raise ValueError("vocabulary has holes")
    offsets, pool = [], bytearray()
    for t in by_id:
        offsets.append(len(pool))
        pool.extend(t)
    offsets.append(len(pool))
    return struct.pack(">II", vocab, len(pool)) + b"".join(struct.pack(">I", o) for o in offsets) + bytes(pool)


def build_prompts(model_dir: Path) -> tuple[bytes, list[dict]]:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(model_dir))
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


def main() -> None:
    ap = argparse.ArgumentParser()
    root = Path("eval_outputs/open_checkpoints/smollm2-135m-instruct-" + MODEL_REVISION)
    ap.add_argument("--model-dir", type=Path, default=root / "mlx-int4-group64")
    ap.add_argument("--output", type=Path, default=root / "smollm2-g64-full.t64f")
    ap.add_argument("--allow-hash-mismatch", action="store_true",
                    help="accept a locally re-quantized checkpoint whose bytes differ from the pinned one")
    args = ap.parse_args()
    ckpt_path = (args.model_dir / "model.safetensors").resolve()
    h = hashlib.sha256()
    with ckpt_path.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    if h.hexdigest() != CHECKPOINT_SHA256:
        if not args.allow_hash_mismatch:
            raise ValueError(f"checkpoint hash mismatch {h.hexdigest()}")
        print(f"WARNING: checkpoint {h.hexdigest()} != pinned {CHECKPOINT_SHA256}", flush=True)
    ck = Checkpoint(ckpt_path)
    cfg = json.loads((args.model_dir / "config.json").read_text())
    vocab, hidden, layers = cfg["vocab_size"], cfg["hidden_size"], cfg["num_hidden_layers"]
    assert (vocab, hidden, layers) == (49152, 576, 30)

    names = ["model.embed_tokens"]
    for L in range(layers):
        names += [f"model.layers.{L}.{m}" for m, _ in LAYER_MATS]
    norms = bytearray()
    for L in range(layers):
        for n in ("input_layernorm", "post_attention_layernorm"):
            v = bf16_to_f32(ck.tensor(f"model.layers.{L}.{n}.weight", "BF16", "<u2"))
            norms += v.astype(">f4").tobytes()
    norms += bf16_to_f32(ck.tensor("model.norm.weight", "BF16", "<u2")).astype(">f4").tobytes()
    tok_table = build_token_table(args.model_dir / "tokenizer.json", vocab)
    prompts, prompt_meta = build_prompts(args.model_dir)

    dir_off = HEADER_BYTES
    norms_off = align(dir_off + len(names) * DIR_ENTRY)
    tok_off = align(norms_off + len(norms))
    prompt_off = align(tok_off + len(tok_table))
    data_off = align(prompt_off + len(prompts))

    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    entries = []
    with out.open("wb") as f:
        f.seek(data_off)
        for name in names:
            codes, sc, bi = ck.qmatrix(name)
            rows, cols = codes.shape
            slab = min(rows, SLAB_ROWS)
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
            entries.append((rows, cols, slab, rows // slab, off, slab_bytes, slab * groups * 32, 0))
            print(f"{name}: {rows}x{cols} slab={slab} off={off}", flush=True)
        total = f.tell()
        f.seek(dir_off)
        for e in entries:
            f.write(struct.pack(">8I", *e))
        f.seek(norms_off); f.write(norms)
        f.seek(tok_off); f.write(tok_table)
        f.seek(prompt_off); f.write(prompts)
        header = bytearray(HEADER_BYTES)
        header[0:8] = b"T64SMF03"
        fields = [1, total, vocab, hidden, layers, cfg["intermediate_size"],
                  cfg["num_attention_heads"], cfg["num_key_value_heads"], 64, GROUP, SLAB_ROWS,
                  dir_off, len(names), norms_off, tok_off, len(tok_table), prompt_off,
                  len(PROMPTS), 1, 2, MAX_PROMPT_TOKENS]
        struct.pack_into(">21I", header, 8, *fields)
        struct.pack_into(">ff", header, 8 + 21 * 4, float(cfg["rope_theta"]), float(cfg["rms_norm_eps"]))
        header[128:160] = h.digest()
        f.seek(0); f.write(header)
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    manifest = {"format": "T64SMF03 v3", "model_revision": MODEL_REVISION,
                "source_checkpoint_sha256": h.hexdigest(), "pinned_checkpoint_sha256": CHECKPOINT_SHA256, "pack_bytes": total,
                "pack_sha256": sha, "slab_rows": SLAB_ROWS, "prompts": prompt_meta,
                "offsets": {"dir": dir_off, "norms": norms_off, "tokens": tok_off,
                            "prompts": prompt_off, "data": data_off}}
    out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=1))
    print("wrote", out, total, sha)


if __name__ == "__main__":
    main()
