"""Resolve CPU model settings from an export and its optional resolved arm."""

import math
import subprocess


def file_digest(path):
    with open(path, "rb") as stream:
        result = subprocess.run(
            ["zhash", "-"], stdin=stream, capture_output=True, text=True, check=True
        )
    digest, _, _ = result.stdout.partition(" ")
    if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
        raise ValueError(f"Invalid zhash output for {path}")
    return digest


def model_config(checkpoint, resolved):
    model = checkpoint["model"]
    saved = checkpoint.get("env") or {}
    arm = resolved.get("env", {})
    env = {}

    def setting(name, convert, default=None):
        key = f"T64_{name}"
        values = [convert(src[key]) for src in (saved, arm) if key in src]
        if values and values[0] != values[-1]:
            raise ValueError(f"{key} differs between checkpoint and resolved arm")
        value = values[0] if values else default
        if value is None:
            raise ValueError(f"Supply {key} in the resolved arm for this checkpoint")
        env[key] = str(value)
        return value

    experts, hidden, width = model["core.0.gate"].shape
    shared = model["core.0.up_shared"].shape[0]
    shared_ffn = model["core.0.shared.gate.weight"].shape[0]
    passes = (len(model["attention_gain"]) - 3) // 5
    vocab, embed_width = model["embedding.weight"].shape
    if width != embed_width or len(model["attention_gain"]) != 5 * passes + 3:
        raise ValueError("Invalid N1 checkpoint geometry")
    qk_norm = int(any(key.endswith(".attention.q_norm") for key in model))
    for name, actual in (
        ("EXPERTS", experts),
        ("EXPERT_HIDDEN", hidden),
        ("HYBRID_SHARED", shared),
        ("SHARED_FFN", shared_ffn),
        ("PASSES", passes),
        ("QK_NORM", qk_norm),
    ):
        if setting(name, int, actual) != actual:
            raise ValueError(f"T64_{name} disagrees with checkpoint tensors")

    topk = setting("TOPK", int, checkpoint.get("topk"))
    if not 1 <= topk <= experts or int(checkpoint.get("topk", topk)) != topk:
        raise ValueError("T64_TOPK disagrees with checkpoint routing")
    form = setting("EXPERT_FORM", str, "hybrid")
    if form != "hybrid" or model["core.0.up_shared"].ndim != 2:
        raise ValueError("Console calibration requires hybrid experts")
    gain = setting("EXPERT_GAIN", float)
    pregate = setting("PREGATE", int, 1)
    if not math.isfinite(gain) or gain <= 0 or pregate not in (0, 1):
        raise ValueError("Invalid expert gain or pregate setting")

    # The trainer uses the same projections for native GQA and repeated KV heads.
    gqa = resolved.get("execution", {}).get("gqa", checkpoint.get("gqa", True))
    if not isinstance(gqa, bool) or gqa != checkpoint.get("gqa", gqa):
        raise ValueError("Resolved GQA execution disagrees with checkpoint metadata")

    def gate_mode(value):
        return str(value) or "none"

    gate = setting("ATTN_GATE", gate_mode, "none")
    has_gate = any(key.endswith(".attention.gate_weight") for key in model)
    if gate not in ("none", "head") or has_gate != (gate == "head"):
        raise ValueError("T64_ATTN_GATE disagrees with checkpoint tensors")
    if has_gate:
        start = setting("ATTN_GATE_START", str)
        if start not in ("fresh", "graft"):
            raise ValueError("T64_ATTN_GATE_START must be fresh or graft")
    else:
        # Older model trees predate the gate setting.
        del env["T64_ATTN_GATE"]

    site2 = setting("ENGRAM_SITE2", str, "")
    if site2 not in ("", "reuse", "own") or bool(site2) != (
        "site2_key.weight" in model
    ):
        raise ValueError("T64_ENGRAM_SITE2 disagrees with checkpoint tensors")
    rows, stored_width = model["engram.rows.weight"].shape
    engram_width = stored_width - (32 if site2 == "own" else 0)
    if setting("ENGRAM_WIDTH", int, engram_width) != engram_width:
        raise ValueError("T64_ENGRAM_WIDTH disagrees with checkpoint tensors")
    o4_bits = setting("ENGRAM_O4_BITS", int, 18)
    if not 10 <= o4_bits <= 24:
        raise ValueError("T64_ENGRAM_O4_BITS must be in 10..24")
    remaining = rows - (1 << 22) - 4 * (1 << o4_bits)
    o3_rows = remaining // 3
    if o3_rows <= 0 or o3_rows & (o3_rows - 1) or remaining != 3 * o3_rows:
        raise ValueError("Engram row count disagrees with T64_ENGRAM_O4_BITS")
    o3_bits = o3_rows.bit_length() - 1
    if setting("ENGRAM_O3_BITS", int, o3_bits) != o3_bits:
        raise ValueError("T64_ENGRAM_O3_BITS disagrees with checkpoint tensors")

    for name in (
        "DENSE_WINDOW",
        "HIST",
        "HOLD",
        "KEEP",
        "PASS_BIAS",
        "PASS_EMBED",
        "ROUTER_IN16",
        "ROUTER_TEMP",
    ):
        key = f"T64_{name}"
        if key in saved or key in arm:
            setting(name, str)
    env.update(T64_CONTEXT="128", T64_FUSED_ATTN="0", T64_TILE="0")
    return {
        "ctx": 128,
        "width": width,
        "vocab": vocab,
        "moe": [experts, hidden, topk],
        "passes": passes,
        "shared_ffn": shared_ffn,
        "pregate": bool(pregate),
        "gqa": gqa,
        "refinement": 128,
        "expert_form": [form, gain, shared],
        "checkpoint_progress": [int(value) for value in checkpoint["progress"]],
        "env": env,
    }
