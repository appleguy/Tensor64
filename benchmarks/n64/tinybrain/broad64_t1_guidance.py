"""Frozen T1 question guidance against matched WRX controls, no training."""
import argparse
import json
from pathlib import Path
import subprocess
import time

EVALUATOR = "274a763b650d46c50762f13b03b5cd6421bc716a6d3e3ce47856be0ea493b9d5"
CONTROL = {
    6144: "5c59810d6edd3bfacb76a93ebbefa47bc02050df873586feff4c3e95aae4f69b",
    8192: "0de5bfa05b4e8f77ad5499981995fac51d3b8eaead30c358a6e562e8a3b28e46",
}
BLANK = "Question:\nAnswer:"
SCALE = 1.5  # Sanchez et al., ICML 2024, Fig. 2. No search on Broad64.


def evaluator(path):
    source = path.read_bytes()
    if subprocess.check_output(["zhash", "-"], input=source).decode().split()[0] != EVALUATOR:
        raise ValueError("Unexpected T1 evaluator")
    # Expose pre-argmax scores. Preserve the exact 1134 loader, batching and stop logic.
    original = b"return logits[:, -1].argmax(-1).tolist()"
    if source.count(original) != 1:
        raise ValueError("Cannot locate evaluator logits")
    scope = {"__name__": "t1_guidance"}
    exec(compile(source.replace(original, b"return logits[:, -1].float()"), str(path), "exec"), scope)
    return scope


def guided_panel(generate, tok, prompts, predict, control, stats):
    if [(r["id"], r["prompt_ids"]) for r in control] != list(prompts.items()):
        raise ValueError("Control prompt mismatch")
    blank = tok.encode(BLANK, add_special_tokens=False).ids
    if not 0 < len(blank) < min(map(len, prompts.values())):
        raise ValueError("Invalid blank question template")
    # Match complete prefixes rather than looking for a delimiter inside the reply.
    names = {tuple(ids): k for k, ids in prompts.items()}
    sizes = sorted(set(map(len, names)))
    if len(names) != len(prompts) or any(ids[:n] in names for ids in names for n in sizes if n < len(ids)):
        raise ValueError("Ambiguous question prefix")
    traces = {key: dict(plain=[], blank=[]) for key in prompts}
    phases = {name: dict(ids=0, calls=0, question_s=0., extra_s=0., question_positions=0,
                         blank_positions=0) for name in ("first", "later")}

    def choose(rows):
        length = next(n for n in sizes if tuple(rows[0][:n]) in names)
        keys = [names[tuple(row[:length])] for row in rows]
        null = [blank + row[length:] for row in rows]
        phase = phases["first" if length == len(rows[0]) else "later"]
        start = time.perf_counter()
        question = predict(rows)
        plain = question.argmax(-1).tolist()  # host-visible decisions synchronize CUDA
        middle = time.perf_counter()
        prior = predict(null)
        empty = prior.argmax(-1).tolist()
        selected = (prior + SCALE * (question - prior)).argmax(-1).tolist()
        end = time.perf_counter()
        if "first_batch_s" not in stats:
            stats.update(first_batch_s=end-start, first_batch_size=len(rows))
            if "started" in stats:
                stats["host_start_to_first_batch_s"] = end - stats.pop("started")
        phase["ids"] += len(rows)
        phase["calls"] += 1
        phase["question_s"] += middle-start
        phase["extra_s"] += end-middle
        phase["question_positions"] += sum(map(len, rows))
        phase["blank_positions"] += sum(map(len, null))
        for key, base, other in zip(keys, plain, empty, strict=True):
            traces[key]["plain"].append(base)
            traces[key]["blank"].append(other)
        return selected

    records = generate(tok, prompts, choose)
    for item, old in zip(records, control, strict=True):
        trace = traces[item["id"]]
        if (item["id"] != old["id"] or len(item["ids"]) != len(trace["plain"])
                or len(item["ids"]) + len(item["prompt_ids"]) > 128):
            raise ValueError("Invalid trajectory")
        # A free-running control is comparable only up to the first divergent choice.
        shared = 0
        drift = 0
        for new, saved, plain in zip(item["ids"], old["ids"], trace["plain"]):
            shared += 1
            drift += plain != saved
            if new != saved:
                break
        trace.update(shared_decisions=shared, plain_drift=drift)
    later = phases["later"]
    stats.update(phases=phases, blank_ids=blank, choices_on_guided_history=traces,
                 later_s_per_id=(later["question_s"] + later["extra_s"]) / later["ids"]
                 if later["ids"] else None)
    return records


def evaluate(args):
    scope = evaluator(args.evaluator)
    control = json.loads(scope["checked"](args.control.read_bytes(), CONTROL[args.step]))
    if (control["checkpoint"]["step"] != args.step or control["prefix"] != ""
            or control["evaluator_sha256"] != EVALUATOR or len(control["records"]) != 64):
        raise ValueError("Expected plain 1134 control")
    generate = scope["generate"]
    stats = {}
    if args.preflight:
        from tokenizers import Tokenizer
        import torch
        tok = Tokenizer.from_str(scope["checked"](args.tokenizer.read_bytes(), scope["PYRA"]).decode())
        prompts = scope["render"](args.prompts.read_bytes(), tok)
        scope["checked"](args.engine.read_bytes(), scope["ENGINE"])
        def stub(rows):
            scores = torch.zeros(len(rows), 4)
            scores[:, 1] = 1
            return scores
        rows = guided_panel(generate, tok, prompts, stub, control["records"], stats)
        print("CPU preflight", args.step, len(rows), stats["blank_ids"], flush=True)
        return
    if args.output.exists():
        raise FileExistsError(args.output)
    scope["generate"] = lambda tok, prompts, predict: guided_panel(
        generate, tok, prompts, predict, control["records"], stats)
    args.device = "cuda:0"
    args.smoke = False
    args.checkpoint = str(args.root / f"step-{args.step:06d}.pt")
    stats["started"] = time.perf_counter()
    result = scope["run"](args)
    for key in ("checkpoint", "panel_sha256", "tokenizer_sha256", "precision",
                "generated", "context", "policy"):
        if result[key] != control[key]:
            raise ValueError(f"Unmatched 1134 field {key}")
    result.update(diagnostic="t1.question.guidance", scale=SCALE, blank=BLANK,
                  evaluator_sha256=EVALUATOR, control_sha256=CONTROL[args.step],
                  host_panel_s=result.pop("decode_seconds"), guidance=stats)
    args.output.mkdir()
    with (args.output / "guided.json").open("x") as f:
        json.dump(result, f, allow_nan=False)
    print(args.step, result["generated"], stats["phases"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("evaluator", "tokenizer", "engine", "prompts", "root", "control", "output"):
        parser.add_argument("--" + field, required=True, type=Path)
    parser.add_argument("--step", required=True, type=int, choices=CONTROL)
    parser.add_argument("--preflight", action="store_true")
    evaluate(parser.parse_args())
