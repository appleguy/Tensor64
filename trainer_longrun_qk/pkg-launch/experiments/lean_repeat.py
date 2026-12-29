"""Replay saved answer prefixes until a generated four-token sequence would repeat."""
import argparse
import json
from pathlib import Path
import time
from types import ModuleType

PINS = {"haidass": "ff30b4964febe50e2a89b4c58059dee3ceee35f6e5f2bab4210919d453d43f57",
        "h12kv4": "5cb27b3d4624d8e1c8cf5ba8c7fd637f50d2bcf2c434fce392ec092c96de3b95"}


def blocked(tokens):
    return {tokens[i+3] for i in range(len(tokens)-3) if tokens[i:i+3] == tokens[-3:]}


def branch(tokens):
    seen = set()
    for i in range(3, len(tokens)):
        span = tuple(tokens[i-3:i+1])
        if span in seen:
            return i
        seen.add(span)
    return None


def resume(base, tok, net, controls, prompts, preflight):
    import torch
    stems = {}
    by_id = {}
    for r in controls:
        k = r["id"]
        if k in by_id or r["prompt_ids"] != prompts[k]:
            raise ValueError("Different original prompt")
        by_id[k] = r
        pos = branch(r["ids"])
        if pos is not None:
            assert r["ids"][pos] in blocked(r["ids"][:pos])
            stems[k] = r["ids"][:pos]
    if len(by_id) != len(prompts) or len(prompts) != 64:
        raise ValueError("Incomplete panel")
    active = {k: prompts[k] for k in stems}
    for k, p in active.items():
        if any(other != k and q[:len(p)] == p for other, q in active.items()):
            raise ValueError("Ambiguous prefix")

    @torch.inference_mode()
    def predict(rows):
        picks, infer = [], []
        for row in rows:
            k = next(k for k, p in active.items() if row[:len(p)] == p)
            ids = row[len(active[k]):]
            if len(ids) < len(stems[k]):
                picks.append(stems[k][len(ids)])
            else:
                infer.append((len(picks), blocked(ids)))
                picks.append(None)
        if infer:
            x = torch.tensor([rows[i] for i, _ in infer], device="cuda:0")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = net(x, lexical=False, pkm=False)[0][:, -1].float()
            for j, (_, banned) in enumerate(infer):
                if banned:
                    logits[j, list(banned)] = -torch.inf
            for (i, _), token in zip(infer, logits.argmax(-1).tolist(), strict=True):
                picks[i] = token
        return picks

    print(len(stems), "branches among", len(prompts), "prompts", flush=True)
    if not preflight:
        for r in base.generate(tok, active, predict):
            k = r["id"]
            n = len(stems[k])
            assert r["ids"][:n] == stems[k] and r["ids"][n] != by_id[k]["ids"][n]
            by_id[k] = r
        assert all(branch(r["ids"]) is None for r in by_id.values())
    return [by_id[k] for k in prompts], {k:len(v) for k,v in stems.items()}


def main():
    from tokenizers import Tokenizer
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("loader", "tokenizer", "prompts", "base-eval"):
        parser.add_argument("--" + key, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--output", type=Path)
    args = parser.parse_args()
    loader = ModuleType("lean_arc_loader")
    exec(compile(args.loader.read_bytes(), "lean_arc_loader.py", "exec"), loader.__dict__)
    _, _, scorer, *_ = loader.sources()
    base = scorer.pinned_module(args.base_eval, "t1_broad64_eval", scorer.BASE)
    tok = Tokenizer.from_str(base.checked(args.tokenizer.read_bytes(), base.PYRA).decode())
    prompts = base.render(args.prompts.read_bytes(), tok)
    if args.output:
        args.output.mkdir(exist_ok=False)
    for job, name in ((1210, "haidass"), (1204, "h12kv4")):
        net, identity = loader.load(job, device="cpu" if args.preflight else "cuda:0")
        raw = Path(identity["path"]).with_name("broad64.json").read_bytes()
        control = json.loads(base.checked(raw, PINS[name]))
        for k in ("path", "step", "parent_result", "reply_updates", "seed", "train", "held"):
            if identity[k] != control["checkpoint"][k]:
                raise ValueError(k)
        start = time.monotonic()
        records, stems = resume(base, tok, net, control["records"], prompts, args.preflight)
        if args.output:
            report = dict(control, records=records, diagnostic="lean.qa2.repeat", source_job=job,
                          control=PINS[name], retained_ids=stems, decode_seconds=time.monotonic()-start)
            (args.output / (name + ".json")).write_text(json.dumps(report) + "\n")
        del net


if __name__ == "__main__":
    main()

# Tensor64 Training Lead · Codex GPT-6 · 01a2ac1e-73f2-7923-acfc-75a2f169345a · trial-dlq.12.53.3
