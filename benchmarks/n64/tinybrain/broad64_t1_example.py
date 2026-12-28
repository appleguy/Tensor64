"""One fixed demonstration on T1. Keep both native WRX controls outside official scoring."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import subprocess
import time

EVALUATOR = "274a763b650d46c50762f13b03b5cd6421bc716a6d3e3ce47856be0ea493b9d5"
PREFIX = "Question: What do you call a baby goat?\nAnswer: A kid.\n"


def example_prompts(tok, prompts):
    lead = tok.encode(PREFIX, add_special_tokens=False).ids
    result = {}
    for key, ids in prompts.items():
        text = PREFIX + tok.decode(ids, skip_special_tokens=False)
        whole = tok.encode(text, add_special_tokens=False).ids
        if whole != lead + ids or len(whole) >= 128 or min(whole) < 2:
            raise ValueError(f"Unexpected prefix boundary or prompt length for {key}")
        result[key] = whole
    return result


def evaluate(args):
    # Consume each pipe once. Keep the evaluator's prediction and stopping code intact.
    source = args.evaluator.read_bytes()
    if subprocess.check_output(["zhash", "-"], input=source).decode().split()[0] != EVALUATOR:
        raise ValueError("Unexpected T1 evaluator")
    scope = {"__name__": "t1_example"}
    exec(compile(source, "eval.py", "exec"), scope)
    generate = scope["generate"]

    def both(tok, prompts, predict):
        example = example_prompts(tok, prompts)
        records = {}
        for label, batch in (("control", prompts), ("example", example)):
            start = time.monotonic()
            items = generate(tok, batch, predict)
            records[label] = (items, time.monotonic() - start)
        return records

    scope["generate"] = both
    params = SimpleNamespace(device="cuda:0", smoke=False, preflight=False)
    for name in ("engine", "tokenizer", "prompts"):
        payload = getattr(args, name).read_bytes()
        setattr(params, name, SimpleNamespace(read_bytes=lambda data=payload: data))
    args.output.mkdir(parents=True, exist_ok=True)
    for step in (6144, 8192):
        params.step = step
        params.checkpoint = str(args.root / f"step-{step:06d}.pt")
        result = scope["run"](params)
        for label, (items, seconds) in result.pop("records").items():
            if len(items) != 64 or any(len(r["ids"]) + len(r["prompt_ids"]) > 128 for r in items):
                raise ValueError("Incorrect evaluation budget")
            data = dict(result, records=items, generated=len(items), decode_seconds=seconds,
                        diagnostic="t1.opening.example", evaluator_sha256=EVALUATOR,
                        prefix=PREFIX if label == "example" else "")
            with (args.output / f"{step}-{label}.json").open("x") as f:
                json.dump(data, f, ensure_ascii=False)
            print(step, label, len(items), seconds, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("evaluator", "tokenizer", "engine", "prompts", "root", "output"):
        parser.add_argument("--" + field, required=True, type=Path)
    evaluate(parser.parse_args())
