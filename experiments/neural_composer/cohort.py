"""Deterministic, CPU-only, matched-data small-model music benchmark.

Reports quality only. Never implies N64 throughput, content rights, or
musical listener preference. Does not use CUDA or MPS.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from . import baseline, dataset, model, event_baseline


def _first(manifest, split, count, min_length=49):
    result = []
    for song_id, rows in dataset.iter_scores(manifest, split):
        if len(rows) >= min_length:
            result.append((song_id, rows))
        if len(result) >= count:
            break
    if not result:
        raise ValueError("no usable " + split + " songs")
    return result


def _windows(items, sequence, seed, count=48):
    rng = random.Random(seed)
    for _ in range(count):
        song_id, rows = rng.choice(items)
        offset = rng.randrange(len(rows) - sequence)
        yield song_id, rows[offset:offset + sequence + 1]


def _markov_eval(reference, windows):
    losses, correct, tokens = 0.0, 0.0, 0
    for _, rows in windows:
        report = baseline.score(reference, rows)
        n = report["tokens"]
        losses += report["nll_nats"] * n
        correct += report["top1_accuracy"] * n
        tokens += n
    return {"tokens": tokens, "nll_nats": losses/tokens,
            "perplexity": math.exp(losses/tokens), "top1_accuracy": correct/tokens}


def run(manifest, output, *, train_songs=32, valid_songs=16, sequence=48,
        steps=64, seed=1996, model_hidden=(64, 128)):
    manifest, output = Path(manifest), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    training = _first(manifest, "train", train_songs, sequence+1)
    validation = _first(manifest, "valid", valid_songs, sequence+1)
    windows = list(_windows(validation, sequence, seed + 1))
    # Hash split IDs and offsets by hashing complete fixture rows of the evaluation
    # windows; no copyrighted content appears in the report.
    window_sha = hashlib.sha256(
        b"".join(bytes(note for row in rows for note in row) for _, rows in windows)
    ).hexdigest()
    markov = baseline.fit(rows for _, rows in training)
    baseline_report = _markov_eval(markov, windows)
    event_model = event_baseline.fit(rows for _,rows in training)
    event_report = event_baseline.evaluate_windows(event_model, windows)
    baseline.save(output / "markov2.json", markov)
    report = {
        "schema": "t64composer-matched-cohort-v1",
        "limitations": ["NLL is not listening quality", "No N64 execution evidence",
                        "A sampled 48-step continuation is not a full composition",
                        "Personal-research-only musical content, no redistribution rights granted"],
        "input_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "seed": seed, "train_song_ids_sha256": hashlib.sha256(
            "\n".join(song_id for song_id,_ in training).encode()).hexdigest(),
        "valid_song_ids_sha256": hashlib.sha256(
            "\n".join(song_id for song_id,_ in validation).encode()).hexdigest(),
        "window_contents_sha256": window_sha,
        "train_songs": len(training), "valid_songs": len(validation),
        "evaluation_windows": len(windows), "sequence": sequence,
        "results": {"markov2": baseline_report, "event_hold_change": event_report},
        "steps": steps,
    }
    if model_hidden:
        import torch
        torch.set_num_threads(min(4, torch.get_num_threads()))
        for hidden in model_hidden:
            checkpoint = output / f"gru{hidden}.pt"
            result = model.train(manifest, checkpoint, hidden=hidden, embed=16,
                                 layers=2, steps=steps, sequence=sequence,
                                 batch_size=4, max_songs=train_songs, seed=seed)
            # Use precisely the same sampled windows as Markov, rather than
            # calling evaluate_rows with a different RNG corpus.
            net = model.load_checkpoint(checkpoint)
            nll = 0.0
            correct = tokens = 0
            with torch.no_grad():
                for _, clip in windows:
                    x = torch.tensor([[list(r) for r in clip[:-1]]], dtype=torch.long)
                    y = torch.tensor([[list(r) for r in clip[1:]]], dtype=torch.long)
                    logits, _ = net(x)
                    # Match Markov evaluation exactly: first two score rows
                    # condition the prediction; score target rows 2..end.
                    logits = logits[:, 1:].reshape(-1,128)
                    y = y[:, 1:].reshape(-1)
                    nll += float(torch.nn.functional.cross_entropy(
                        logits, y, reduction="sum"))
                    correct += int((logits.argmax(-1) == y).sum())
                    tokens += y.numel()
            report["results"][f"gru{hidden}"] = {
                "parameters": result["parameters"], "steps": steps, "tokens": tokens,
                "nll_nats": nll / tokens, "perplexity": math.exp(nll / tokens),
                "top1_accuracy": correct / tokens,
            }
    (output / "results.json").write_text(
        json.dumps(report, sort_keys=True, indent=2) + "\n"
    )
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--train-songs", type=int, default=32)
    ap.add_argument("--valid-songs", type=int, default=16)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--seed", type=int, default=1996)
    ap.add_argument("--markov-only", action="store_true")
    args = ap.parse_args()
    report = run(args.manifest, args.out,
                 train_songs=args.train_songs, valid_songs=args.valid_songs,
                 steps=args.steps, seed=args.seed,
                 model_hidden=() if args.markov_only else (64,128))
    print(json.dumps(report["results"], sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
