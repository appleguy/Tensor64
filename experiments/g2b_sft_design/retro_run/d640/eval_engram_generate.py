"""Matched D640 parent generations, with and without the trained Engram injection."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path

from experiments.g2b_sft_design.retro_run.d640.eval_tinystories_continuation import (
    BATCH, CAP, CTX, PANEL, PARENT, ROPE_SOURCE, TOKENIZER, VALIDATION,
    generate, pinned, prompts,
)
from experiments.g2b_sft_design.templates import NAMES, load_tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("panel", "validation", "tokenizer", "rope-export", "checkpoint", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--preflight", action="store_true")
    a = parser.parse_args()
    for path, sha in ((a.panel, PANEL), (a.validation, VALIDATION),
                      (a.tokenizer, TOKENIZER), (a.rope_export / "x5_resident.bin", ROPE_SOURCE)):
        pinned(path, sha)
    rows = [json.loads(line) for line in a.panel.read_text().splitlines()]
    refs = [json.loads(line) for line in a.validation.read_text().splitlines()]
    tok = load_tokenizer(a.tokenizer)
    prefix = prompts(rows, refs, tok)
    if len(rows) != 24:
        raise ValueError("expected 24 exact prompts")
    if a.preflight:
        print(json.dumps({"prompts": len(prefix), "min_ids": min(map(len, prefix)),
                          "max_ids": max(map(len, prefix))}))
        return
    if a.out.exists():
        raise ValueError("refusing to overwrite an evaluation")
    pinned(a.checkpoint, PARENT)

    import torch
    from codesign.numerics_v1.cuda_qat import linear_batched_fp64_ste
    from codesign.numerics_v1.g3_rope import exported_rope_context
    from codesign.numerics_v1.shared_qat_integration import shared_c_qat
    from experiments.t64_quality import runtime_qat
    from experiments.t64_quality.t64cs_hybrid import build_model

    if torch.cuda.device_count() != 1 or "3090" not in torch.cuda.get_device_name(0):
        raise RuntimeError("exactly one admitted RTX 3090 required")
    with Path(runtime_qat.__file__).open("rb") as stream:
        dots_sha = file_digest(stream, "sha256").hexdigest()
    if dots_sha != "c2fcdee824253639bcbbb74944435e6093e816ce96e016c7e4133b18a425cb14":
        raise RuntimeError("exact-dot CUDA implementation is not the loaded source")
    torch.set_num_threads(8)
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    model = build_model(ck["arch_config"])
    model.load_state_dict(ck["model_state_dict"], strict=True)
    del ck
    model = model.to("cuda").eval()
    if model.engram is None or model.engram_muted:
        raise RuntimeError("expected unmuted native Engram")
    model.enable_qat(True)
    model.set_qat_scale("q15")
    model.moe_dispatch = "static"
    for layer in model.blocks:
        if layer.experts is not None:
            layer.experts.dispatch_mode = "static"

    a.out.mkdir(mode=0o700)
    for label, mute in (("on", False), ("muted", True)):
        model.engram_muted = mute
        with exported_rope_context(model, a.rope_export), shared_c_qat(
                model, g3_attention=True, g3_ops=True, g3_head=True,
                g3_engram_epilogue=False, g3_router=True,
                _linear=linear_batched_fp64_ste, _device="cuda"):
            generated = generate(model, prefix, "cuda")
        if len(generated) != len(rows):
            raise RuntimeError("incomplete panel")
        print(f"{label}: {len(generated)} generated", flush=True)
        with (a.out / (label + ".jsonl")).open("x") as out:
            for r, (ids, stop) in zip(rows, generated):
                decoded = tok.decode([i for i in ids if i >= len(NAMES)], skip_special_tokens=True)
                out.write(json.dumps({"id": r["id"], "prompt": r["prompt"], "ids": ids,
                                      "stop": stop, "text": decoded}, ensure_ascii=False) + "\n")
    (a.out / "binding.json").write_text(json.dumps({
        "checkpoint": PARENT, "panel": PANEL, "validation": VALIDATION, "tokenizer": TOKENIZER,
        "rotary_asset": ROPE_SOURCE, "ctx": CTX, "cap": CAP, "batch": BATCH, "sampler": "t75",
        "intervention": "model.engram_muted; only trained injection removed",
        "mode": "Q15/shared-C diagnostic, non-C Engram epilogue and exact CUDA attention dots",
        "runtime_qat_sha": dots_sha,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
