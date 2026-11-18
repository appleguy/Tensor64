"""CPU-only D640 packed exposure audit. Counts neither authorize nor launch training."""
import argparse
import hashlib
import json
from pathlib import Path
import random

from experiments.g2b_sft_design import sft_exec_record as rec
from experiments.g2b_sft_design.templates import IGNORE, load_tokenizer

SEQ = 512
BATCH = 4
LEFT = 2


def pinned(path, sha, label):
    if rec.file_sha(path) != sha:
        raise ValueError(f"{label} bytes do not match their supplied pin")


def schedule(windows, batches, seeds, epochs):
    if len(windows) < BATCH or epochs < 1 or len(set(seeds)) != len(seeds) or not seeds:
        raise ValueError("need complete updates and distinct paired seeds")
    if len({w["id"] for w in windows}) != len(windows):
        raise ValueError("duplicate packed window")
    for w in windows:
        if len(w["y"]) != SEQ or not 0 < w["labels"] <= w["tokens"] <= SEQ:
            raise ValueError("invalid packed window geometry")
        if sum(y != IGNORE for y in w["y"]) != w["labels"]:
            raise ValueError("window labels disagree with the trainer mask")
    nominal = sum(w["labels"] for w in windows)
    by_seed = {}
    for seed in seeds:
        rng = random.Random(seed)
        updates = [
            {"epoch": epoch, "batch_digest": rec.digest([w["id"] for w in batch]),
             "rows": len(batch), "labels": sum(w["labels"] for w in batch),
             "tokens": sum(w["tokens"] for w in batch)}
            for epoch in range(1, epochs + 1) for batch in batches(windows, BATCH, rng)
        ]
        if len(updates) != epochs * (len(windows) // BATCH):
            raise ValueError("unexpected number of complete updates")
        by_seed[str(seed)] = dict(
            updates=len(updates), labels=sum(b["labels"] for b in updates),
            non_padding_positions=sum(b["tokens"] for b in updates),
            dropped_labels=nominal*epochs - sum(b["labels"] for b in updates),
            min_update_labels=min(b["labels"] for b in updates),
            max_update_labels=max(b["labels"] for b in updates),
            schedule_sha256=hashlib.sha256(json.dumps(updates, sort_keys=True).encode()).hexdigest(),
        )
    return dict(packed_windows=len(windows), nominal_labels=nominal, seeds=by_seed)


def paired(control, clean):
    if control["seeds"].keys() != clean["seeds"].keys():
        raise ValueError("paired seeds differ")
    fields = ("updates", "labels", "non_padding_positions")
    return {
        seed: {f: clean["seeds"][seed][f] - a[f] for f in fields}
        for seed, a in control["seeds"].items()
    }


def audit(train, train_sha, tokenizer, tokenizer_sha, trainer_sha, seeds, epochs):
    # Delay importing torch/trainer; module tests and the report comparison
    # do not need it. Never construct a model or touch any device.
    from experiments.g2b_sft_design import sft_open as trainer
    pinned(Path(trainer.__file__), trainer_sha, "trainer")
    pinned(train, train_sha, "training records")
    pinned(tokenizer, tokenizer_sha, "tokenizer")
    tok = load_tokenizer(tokenizer)
    docs = trainer.load_raw_story_documents(train, tok)
    windows, _ = trainer.pack_documents(docs, {}, SEQ, LEFT, "train")
    return dict(train_sha256=train_sha, tokenizer_sha256=tokenizer_sha, trainer_sha256=trainer_sha,
                layout=dict(seq=SEQ, left=LEFT, batch=BATCH, epochs=epochs, objective="raw-story"),
                document_count=len(docs), **schedule(windows, trainer.batches, seeds, epochs))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "tokenizer"):
        cli.add_argument(f"--{name}", type=Path, required=True)
        cli.add_argument(f"--{name}-sha", required=True)
    cli.add_argument("--trainer-sha", required=True)
    cli.add_argument("--seeds", nargs="+", type=int, required=True)
    cli.add_argument("--epochs", type=int, default=1)
    cli.add_argument("--clean", type=Path)
    cli.add_argument("--clean-sha")
    args = vars(cli.parse_args())
    clean, clean_sha = args.pop("clean"), args.pop("clean_sha")
    if bool(clean) != bool(clean_sha):
        cli.error("--clean and --clean-sha must be supplied together")
    control = audit(**args)
    result = {"control": control, "launch_authorized": False}
    if clean:
        if clean_sha == args["train_sha"]:
            cli.error("paired dataset pins must be distinct")
        candidate = audit(**dict(args, train=clean, train_sha=clean_sha))
        deltas = paired(control, candidate)
        result.update(clean=candidate, deltas=deltas,
                      exact_exposure_match=all(not any(d.values()) for d in deltas.values()))
    print(json.dumps(result, sort_keys=True, indent=2))
    if clean and not result["exact_exposure_match"]:
        raise SystemExit(2)
