"""Same-checkpoint Engram mute screen on the pinned TinyStories dev panel."""

import argparse
from contextlib import contextmanager, nullcontext
import json
from pathlib import Path

from experiments.g2b_sft_design.retro_run.d640.eval_tinystories_continuation import (
    CTX, PARENT, ROPE_SOURCE, TOKENIZER, VALIDATION, pinned,
)
from experiments.g2b_sft_design.templates import BOS, EOS, NAMES, PAD, document, load_tokenizer

MAX_CTX = CTX  # Exact pinned rotary export has 256 positions.
ORDER_ARMS = ("on", "without_2", "muted", "without_3")


def prepare(rows, tok):
    seen = set()
    panel, excluded = [], []
    for row in rows:
        rid = row["record_id"]
        if rid in seen:
            raise ValueError("duplicate held-out record")
        seen.add(rid)
        x, y = document(tok, row["text"])
        if not (2 <= len(x) and x[0] == BOS and y[-1] == EOS
                and min(x[1:]) >= len(NAMES) and x[1:] == y[:-1]):
            raise ValueError("held-out record outside untruncated raw-story template")
        if len(x) > MAX_CTX:
            excluded.append({"id": rid, "tokens": len(x)})
            continue
        panel.append((rid, x, y))
    return panel, excluded


@contextmanager
def remove_order(engram, order):
    """Mask retrieved columns at both projections, preserving native quant geometry."""
    if (engram.training or tuple(engram.orders) != (2, 3) or order not in (2, 3)
            or getattr(engram, "_shared_c_engram_epilogue", None) is not None):
        raise ValueError("expected the eval-only 2/3-order shared projection fixture")
    original = getattr(engram, "_shared_c_engram_linear", None)
    width = engram.heads * engram.d_head
    if not callable(original) or width <= 0 or engram.d_mem != 2 * width:
        raise ValueError("missing or inconsistent shared Engram projection")
    start = engram.orders.index(order) * width
    called = []

    def masked(mem, weight):
        if mem.shape[-1] != engram.d_mem or weight.shape[-1] != engram.d_mem:
            raise ValueError("unexpected Engram projection geometry")
        if weight is engram.k_proj.weight:
            called.append("k")
        elif weight is engram.v_proj.weight:
            called.append("v")
        else:
            raise ValueError("unexpected Engram projection")
        scratch = mem.clone()
        scratch[..., start:start + width] = 0
        return original(scratch, weight)

    engram._shared_c_engram_linear = masked
    try:
        yield
        if called != ["k", "v"]:
            raise ValueError("expected exactly one masked K/V injection")
    finally:
        engram._shared_c_engram_linear = original


def paired(model, panel, *, device, per_order=False):
    import torch
    from torch.nn.functional import cross_entropy

    if model.training or model.engram is None or model.engram_muted:
        raise ValueError("expected an unmuted resident eval checkpoint with Engram")
    left = max(2, max(model.cfg.engram_v2["orders"]) - 1)
    if not panel:
        raise ValueError("empty scoring panel")
    rows = []
    try:
        with torch.no_grad():
            left_ctx = torch.full((1, left), PAD, device=device)
            for index, (rid, x, y) in enumerate(panel):
                # One untouched document per forward: no cross-document history or padding.
                inputs = torch.tensor([x], device=device, dtype=torch.long)
                labels = torch.tensor(y, device=device, dtype=torch.long)
                row = {"id": rid, "text_tokens": len(y) - 1}
                # Cycle arm order; hold the prompt, labels and tensor shape fixed.
                arms = ORDER_ARMS if per_order else ("on", "muted")
                rotation = index % len(arms)
                for arm in arms[rotation:] + arms[:rotation]:
                    model.engram_muted = arm == "muted"
                    intervention = (remove_order(model.engram, int(arm[-1]))
                                    if arm.startswith("without_") else nullcontext())
                    with intervention:
                        logits, _ = model(inputs, left_ctx=left_ctx)
                    if logits.shape[:2] != inputs.shape:
                        raise ValueError("logit shape disagrees with teacher-forced positions")
                    losses = cross_entropy(logits[0].float(), labels, reduction="none")
                    if not torch.isfinite(losses).all():
                        raise ValueError("nonfinite teacher-forced loss")
                    row[arm] = {
                        "text_nll": losses[:-1].double().sum().item(),
                        "eos_nll": losses[-1].item(),
                    }
                rows.append(row)
    finally:
        model.engram_muted = False
    return rows


def summary(rows, *, per_order=False):
    n = sum(r["text_tokens"] for r in rows)
    if not n:
        raise ValueError("no scored content tokens")
    answer = {arm: {"text_ce": sum(r[arm]["text_nll"] for r in rows) / n,
                    "eos_ce": sum(r[arm]["eos_nll"] for r in rows) / len(rows)}
              for arm in (ORDER_ARMS if per_order else ("on", "muted"))}
    return {"stories": len(rows), "text_tokens": n, **answer,
            "delta_text_ce_muted_minus_on": answer["muted"]["text_ce"] - answer["on"]["text_ce"],
            "delta_eos_ce_muted_minus_on": answer["muted"]["eos_ce"] - answer["on"]["eos_ce"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("validation", "tokenizer", "checkpoint", "rope-export", "out"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--per-order", action="store_true")
    args = parser.parse_args()
    if not all((args.validation, args.tokenizer)):
        parser.error("provide pinned validation and tokenizer")
    pinned(args.validation, VALIDATION)
    pinned(args.tokenizer, TOKENIZER)
    items = [json.loads(line) for line in args.validation.read_text().splitlines()]
    panel, excluded = prepare(items, load_tokenizer(args.tokenizer))
    if (len(panel), len(excluded)) != (76, 20):
        raise ValueError("wrong dev panel size")
    if args.preflight:
        print(json.dumps({"stories": len(panel), "min_ctx": min(len(x) for _, x, _ in panel),
                          "max_ctx": max(len(x) for _, x, _ in panel), "excluded_overlong": len(excluded)}))
        return
    if not all((args.checkpoint, args.rope_export, args.out)):
        parser.error("provide pinned parent checkpoint, RoPE export and fresh output path")
    if args.out.exists():
        raise ValueError("output already exists")
    pinned(args.checkpoint, PARENT)
    pinned(args.rope_export / "x5_resident.bin", ROPE_SOURCE)

    import torch
    from codesign.numerics_v1.cuda_qat import linear_batched_fp64_ste
    from codesign.numerics_v1.g3_rope import exported_rope_context
    from codesign.numerics_v1.shared_qat_integration import shared_c_qat
    from experiments.t64_quality.t64cs_hybrid import build_model

    if torch.cuda.device_count() != 1 or "3090" not in torch.cuda.get_device_name(0):
        raise RuntimeError("needs one admitted RTX 3090")
    torch.set_num_threads(8)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = build_model(ck["arch_config"])
    model.load_state_dict(ck["model_state_dict"], strict=True)
    del ck
    model = model.to("cuda").eval()
    model.enable_qat(True)
    model.set_qat_scale("q15")
    model.moe_dispatch = "static"
    for block in model.blocks:
        if block.experts is not None:
            block.experts.dispatch_mode = "static"
    with exported_rope_context(model, args.rope_export), shared_c_qat(
            model, g3_attention=True, g3_ops=True, g3_head=True, g3_engram_epilogue=False,
            g3_router=True, _linear=linear_batched_fp64_ste, _device="cuda"):
        rows = paired(model, panel, device="cuda", per_order=args.per_order)
    receipt = {
        "scope": "paired Engram inference reliance, pinned story dev panel; not generation, packed-C or training ablation",
        "checkpoint": PARENT, "validation": VALIDATION, "tokenizer": TOKENIZER,
        "rope_source": ROPE_SOURCE, "mode": "Q15/shared-C diagnostic, non-C Engram epilogue",
        "summary": summary(rows, per_order=args.per_order), "rows": rows, "excluded_overlong": excluded,
    }
    if args.per_order:
        receipt["intervention"] = ("zero selected retrieved order in both K and V projections; "
                                   "no retraining; does not bypass table lookup or measure resources")
    with args.out.open("x") as f:
        json.dump(receipt, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
