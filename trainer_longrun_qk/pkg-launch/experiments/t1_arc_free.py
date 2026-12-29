"""T1 first-line replies on 32 fixed, screened ARC-Easy validation questions."""
import argparse
import json
from pathlib import Path
import subprocess
from types import ModuleType, SimpleNamespace

import torch
from tokenizers import Tokenizer

ENGINE = "05367a9b33d7b11d573de7694b66abc797bdb1c529664215fba9c4afa5c8000f"
PYRA = "1a76cdfdfd51f95b8e70a60d9e7df3074a92b0f654d0cd4b6c40d28c77edf711"
PANEL = "ab4b021a68b44cefc1e5b8afe81dd9c0deb3fbad408fdb3bc7c6ac5f5befea30"
NATIVE = "dee63ba5cb421fd4674de6086ebc282971b518e766a465123144d2679ed774d6"


def checked(path, expected):
    raw = path.read_bytes()
    if subprocess.check_output(["zhash", "-"], input=raw).decode().split()[0] != expected:
        raise ValueError(f"Unexpected input at {path}")
    return raw


def source(path, name, pin):
    mod = ModuleType(name)
    exec(compile(checked(path, pin), name, "exec"), mod.__dict__)
    return mod


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--step", type=int, choices=[6144, 8192], required=True)
    for key in ("engine", "checkpoint", "tokenizer", "panel", "native"):
        cli.add_argument("--" + key, type=Path, required=True)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--preflight", action="store_true")
    args = cli.parse_args()
    engine = source(args.engine, "v6_throughput", ENGINE)
    native = source(args.native, "native_lm_eval", NATIVE)
    tok = Tokenizer.from_str(checked(args.tokenizer, PYRA).decode())
    rows = json.loads(checked(args.panel, PANEL))
    if len(rows) != 32 or len({r["id"] for r in rows}) != 32:
        raise ValueError("Unexpected ARC validation subset")
    prompts = ["Question: " + r["question"] + "\nAnswer:" for r in rows]
    state = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=True)
    recipe = state["recipe"]
    if (state["step"] != args.step or recipe["study"] != "t1.pretraining.compass"
            or recipe["name"] != "T1" or recipe["origin"] != "random"
            or recipe["engine"] != ENGINE or recipe["tokenizer"] != PYRA or recipe["vocab_size"] != 16384):
        raise ValueError("Wrong T1 checkpoint")
    device = "cpu" if args.preflight else "cuda"
    model = engine.build(False, device, vocab_size=16384, bos_token_id=None).eval()
    model.config.pad_token_id = 0
    model.load_state_dict(state["model"], strict=True)
    assert model.lm_head.weight is model.model.embed_tokens.weight

    class Reader(native.NativeLM):
        def _logits(self, inputs):
            ids = torch.zeros((len(inputs), max(map(len, inputs))), dtype=torch.long, device=self.device)
            for i, seq in enumerate(inputs):
                ids[i, :len(seq)] = torch.as_tensor(seq, device=self.device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return self.model(ids, use_cache=False).logits

    lm = Reader(model, tok, context=128, device=device, batch_size=16,
                vocab=SimpleNamespace(pad=0, eos=1, bos=2, size=16384))
    ids = [lm.tok_encode(p) for p in prompts]
    if not all(0 < len(seq) < 128 for seq in ids):
        raise ValueError("Invalid prompt length")
    print(args.step, len(prompts), max(map(len, ids)), flush=True)
    if args.preflight:
        return
    answers = lm.first_line(prompts, total=128, skip_blank_lines=True)
    records = []
    for row, prefix, answer in zip(rows, ids, answers, strict=True):
        generated = len(answer["tokens"]) + int(answer["stop"] is not None)
        assert len(prefix) + generated <= 128
        records.append(dict(id=row["id"], prompt_ids=prefix, answer=answer, generated=generated,
                            capped=answer["reason"] == "cap"))
    counts = dict(n=len(records), generated=sum(r["generated"] for r in records),
                  capped=sum(r["capped"] for r in records),
                  blank=sum(not r["answer"]["text"].strip() for r in records))
    report = dict(step=args.step, checkpoint=str(args.checkpoint), revision=state["revision"],
                  engine=ENGINE, native=NATIVE, tokenizer=PYRA, panel=PANEL, context=128,
                  precision="BF16 autocast", batch=16, counts=counts, records=records)
    args.output.mkdir(exist_ok=True)
    with (args.output / "arc.json").open("x") as f:
        json.dump(report, f, allow_nan=False)
    print(counts)


if __name__ == "__main__":
    main()
