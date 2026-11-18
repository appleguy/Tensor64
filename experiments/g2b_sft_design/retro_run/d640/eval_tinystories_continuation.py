"""Pinned D640 raw-story generation; run each checkpoint under identical Q15 settings."""
import argparse
import hashlib
import json
from pathlib import Path

from experiments.g2b_sft_design.templates import BOS, EOS, NAMES, PAD, document, load_tokenizer

PANEL = "41fb27ad3b03e82ef06d3fb22a82f4122a510cb8e6a1ae7223b576e6b2fa4ea2"
VALIDATION = "5804a16117639cb093fe01b8b860a5172829d91537cdd29bf0aed31569736f99"
TOKENIZER = "27ac228a3eb01c8935f70d715d4c0550a16afb563325157b7bf3e5742919c611"
ROPE_SOURCE = "d4146955cae35ca91e8c85b5fd09cad5c265ffd6307fcd4324f88b26dc501150"
PARENT = "38e4c26963dd0e4c3d0a7178edfad1e6d66f423c399646028ada84b2c3ae78e3"
FRESH_PANEL = "2470ce74c0996e9b80e614035238f327d58a15f8b562694ffd77165b56d53d8c"
CAP, CTX, BATCH = 128, 256, 12


def pinned(path, expected):
    with path.open("rb") as stream:
        have = hashlib.file_digest(stream, "sha256").hexdigest()
    if have != expected:
        raise ValueError(f"SHA-256 mismatch: {path.name}")


def prompts(rows, references, tok):
    references = {("story-" + row["record_id"]): row["text"] for row in references}
    result, seen = [], set()
    for row in rows:
        text = references.get(row["id"])
        if row["id"] in seen or not text or not text.startswith(row["prompt"]):
            raise ValueError("missing, duplicate or misbound reference")
        prefix, _ = document(tok, row["prompt"])
        full, _ = document(tok, text)
        if (len(prefix) < 2 or prefix[0] != BOS or min(prefix[1:]) < len(NAMES)
                or prefix != full[:len(prefix)] or len(prefix) + CAP > CTX):
            raise ValueError("opening is not an eligible exact training-template token prefix")
        result.append(prefix)
        seen.add(row["id"])
    if not result:
        raise ValueError("empty panel")
    return result


def authored_prefixes(rows, tok):
    families = ("object-continuity", "causal-constraint", "role-distinction")
    want = [(f"fresh-{i+1:02d}", families[i//4]) for i in range(12)]
    if [(row["id"], row["family"]) for row in rows] != want:
        raise ValueError("wrong authored story panel rows")
    result = []
    for row in rows:
        text = row["prompt"]
        if not (text.isascii() and 40 <= len(text) <= 160 and text.endswith(".")):
            raise ValueError("wrong authored opening format")
        prefix, _ = document(tok, text)
        if not (len(prefix) > 1 and prefix[0] == BOS and min(prefix[1:]) >= len(NAMES)
                and len(prefix) + CAP <= CTX):
            raise ValueError("authored opening does not fit the raw document template")
        result.append(prefix)
    if len({tuple(p) for p in result}) != len(result):
        raise ValueError("duplicate authored prefix")
    return result


def stop_reason(last, emitted):
    if last == EOS:
        return "eos"
    if last < len(NAMES):
        return "unexpected_control"
    return "cap" if emitted == CAP else None


def generate(model, prefix, device):
    import torch
    # Match job 29's deterministic existing scoring and router-tie policy.
    from experiments.g2b_sft_design.sft_panel import pick
    cfg = model.cfg
    left = max(2, max(cfg.engram_v2.get("orders", (2, 3))) - 1) if cfg.engram_v2 else 2
    seq = [list(x) for x in prefix]
    stop = [None] * len(seq)
    with torch.no_grad():
        for step in range(CAP):
            live = sorted((i for i in range(len(seq)) if not stop[i]), key=lambda i: len(seq[i]))
            if not live:
                break
            for offset in range(0, len(live), BATCH):
                idx = live[offset:offset + BATCH]
                width = max(len(seq[i]) for i in idx)
                x = torch.tensor([seq[i] + [PAD] * (width - len(seq[i])) for i in idx], device=device)
                logits, _ = model(x, left_ctx=torch.full((len(idx), left), PAD, device=device))
                for j, i in enumerate(idx):
                    row = logits[j, len(seq[i]) - 1]
                    if not torch.isfinite(row).all():
                        raise ValueError("nonfinite logits")
                    token = pick(row, set(seq[i]), "t75")
                    seq[i].append(token)
                    stop[i] = stop_reason(token, step + 1)
    if not all(stop):
        raise RuntimeError("unterminated row")
    return [(row[len(p):], status) for row, p, status in zip(seq, prefix, stop)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "tokenizer"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--authored", action="store_true")
    for name in ("base", "candidate", "rope-export", "out"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--candidate-sha")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.authored == bool(args.validation):
        parser.error("supply --authored or the archived --validation, not both")
    panel_sha = FRESH_PANEL if args.authored else PANEL
    for path, digest in ((args.panel, panel_sha), (args.tokenizer, TOKENIZER)):
        pinned(path, digest)
    tok = load_tokenizer(args.tokenizer)
    rows = [json.loads(line) for line in args.panel.read_text().splitlines()]
    if args.authored:
        prefix = authored_prefixes(rows, tok)
    else:
        pinned(args.validation, VALIDATION)
        refs = [json.loads(line) for line in args.validation.read_text().splitlines()]
        prefix = prompts(rows, refs, tok)
        if len(prefix) != 24:
            raise ValueError("wrong panel size")
    if args.preflight:
        print(json.dumps({"rows": len(rows), "token_counts": [len(p) for p in prefix]}))
        return
    if not all((args.base, args.candidate, args.candidate_sha, args.rope_export, args.out)):
        parser.error("missing comparison inputs")
    if args.out.exists():
        raise ValueError("refuse to overwrite an evaluation")
    pinned(args.base, PARENT)
    pinned(args.candidate, args.candidate_sha)
    pinned(args.rope_export / "x5_resident.bin", ROPE_SOURCE)
    import torch
    from codesign.numerics_v1.cuda_qat import linear_batched_fp64_ste
    from codesign.numerics_v1.g3_rope import exported_rope_context
    from codesign.numerics_v1.shared_qat_integration import shared_c_qat
    from experiments.t64_quality.t64cs_hybrid import build_model

    if args.authored:
        from experiments.t64_quality import runtime_qat
        pinned(Path(runtime_qat.__file__),
               "c2fcdee824253639bcbbb74944435e6093e816ce96e016c7e4133b18a425cb14")
    if torch.cuda.device_count() != 1 or "3090" not in torch.cuda.get_device_name(0):
        raise RuntimeError("needs one admitted RTX 3090")
    torch.set_num_threads(8)
    args.out.mkdir()
    arch = None
    for label, path in (("parent", args.base), ("continued", args.candidate)):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if label == "parent":
            arch = ck["arch_config"]
        elif (ck["arch_config"] != arch or ck.get("sft_parent_sha256") != PARENT
              or ck.get("sft_steps") != 258):
            raise ValueError("not the matched TinyStories continuation")
        model = build_model(arch).to("cuda")
        model.load_state_dict(ck["model_state_dict"], strict=True)
        del ck
        model.eval()
        model.enable_qat(True)
        model.set_qat_scale("q15")
        model.moe_dispatch = "static"
        for block in model.blocks:
            if block.experts is not None:
                block.experts.dispatch_mode = "static"
        with exported_rope_context(model, args.rope_export), shared_c_qat(
                model, g3_attention=True, g3_ops=True, g3_head=True, g3_engram_epilogue=False, g3_router=True,
                _linear=linear_batched_fp64_ste, _device="cuda"):
            generated = generate(model, prefix, "cuda")
        del model
        torch.cuda.empty_cache()
        with (args.out / (label + ".jsonl")).open("x") as f:
            for row, (ids, stop) in zip(rows, generated):
                text = tok.decode([i for i in ids if i >= len(NAMES)], skip_special_tokens=True)
                f.write(json.dumps({"id": row["id"], "prompt": row["prompt"], "ids": ids,
                                    "stop": stop, "text": text}, ensure_ascii=False) + "\n")
    (args.out / "binding.json").write_text(json.dumps({
        "parent": PARENT, "continued": args.candidate_sha, "panel": panel_sha, "validation": None if args.authored else VALIDATION,
        "source_scope": "newly authored; not certified against original pretraining" if args.authored else "TinyStories split",
        "tokenizer": TOKENIZER, "rotary_asset": ROPE_SOURCE, "ctx": CTX, "cap": CAP, "batch": BATCH,
        "sampler": "t75", "mode": "D640 shared-C Q15 diagnostic, not packed-C parity",
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
