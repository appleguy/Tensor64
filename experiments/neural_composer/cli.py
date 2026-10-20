"""Research CLI. Run as: python3 -m experiments.neural_composer.cli ..."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
from . import audio, baseline, dataset, model, score


def main(argv=None):
    p = argparse.ArgumentParser(description="Tensor64 Neural Composer offline pilot")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ingest", help="ingest local NES-MDB MIDI files, never downloads data")
    a.add_argument("--source-root", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--dataset-revision", default="unspecified")
    a.add_argument("--rights-status", choices=["research-only-unverified", "reviewed-cleared"],
                   default="research-only-unverified")
    a.add_argument("--rights-evidence", default="")
    b = sub.add_parser("baseline", help="fit Markov2 on training split")
    b.add_argument("--manifest", type=Path, required=True)
    b.add_argument("--out-model", type=Path, required=True)
    e = sub.add_parser("evaluate", help="evaluate baseline or neural model on held-out split")
    e.add_argument("--manifest", type=Path, required=True)
    e.add_argument("--model", type=Path, required=True)
    e.add_argument("--split", choices=["valid", "test"], default="valid")
    e.add_argument("--max-songs", type=int, default=64)
    t = sub.add_parser("train", help="CPU PyTorch GRU training, never selects CUDA/MPS")
    t.add_argument("--manifest", type=Path, required=True)
    t.add_argument("--out-model", type=Path, required=True)
    t.add_argument("--hidden", type=int, default=128)
    t.add_argument("--embed", type=int, default=16)
    t.add_argument("--layers", type=int, default=2)
    t.add_argument("--steps", type=int, default=20)
    t.add_argument("--sequence", type=int, default=48)
    t.add_argument("--batch-size", type=int, default=4)
    t.add_argument("--max-songs", type=int, default=64)
    t.add_argument("--seed", type=int, default=1996)
    g = sub.add_parser("generate", help="generate a continuation from a T64S seed")
    g.add_argument("--model", type=Path, required=True)
    g.add_argument("--context", type=Path, required=True)
    g.add_argument("--out-score", type=Path, required=True)
    g.add_argument("--steps", type=int, default=192)
    g.add_argument("--seed", type=int, default=1996)
    r = sub.add_parser("render", help="synthesize WAV reference audio")
    r.add_argument("--score", type=Path, required=True)
    r.add_argument("--wav", type=Path, required=True)
    r.add_argument("--seconds", type=float, default=16)
    args = p.parse_args(argv)

    if args.cmd == "ingest":
        m = dataset.ingest(args.source_root, args.out, rights_status=args.rights_status,
                           evidence=args.rights_evidence, dataset_revision=args.dataset_revision)
        result = {"songs": len(m["songs"]), "rejected": len(m["rejected"]),
                  "manifest": str(args.out / "manifest.json")}
    elif args.cmd == "baseline":
        m = baseline.fit(rows for _, rows in dataset.iter_scores(args.manifest, "train"))
        baseline.save(args.out_model, m)
        result = {"model": str(args.out_model), "observations": m["observations"]}
    elif args.cmd == "evaluate":
        if args.model.suffix == ".json":
            m = baseline.load(args.model)
            items = [baseline.score(m, rows) for _, rows in dataset.iter_scores(args.manifest, args.split)]
            if not items:
                raise ValueError("no held-out scores")
            n = sum(a["tokens"] for a in items)
            result = {
                "split": args.split, "tokens": n,
                "nll_nats": sum(a.get("nll_nats", 0)*a["tokens"] for a in items) / n,
                "top1_accuracy": sum(a.get("top1_accuracy", 0)*a["tokens"] for a in items) / n,
            }
            result["perplexity"] = math.exp(result["nll_nats"])
        else:
            result = model.evaluate(args.manifest, args.model, split=args.split, max_songs=args.max_songs)
    elif args.cmd == "train":
        result = model.train(args.manifest, args.out_model, hidden=args.hidden, embed=args.embed,
                             layers=args.layers, steps=args.steps, sequence=args.sequence,
                             batch_size=args.batch_size, max_songs=args.max_songs, seed=args.seed)
    elif args.cmd == "generate":
        context = score.load(args.context)
        if args.model.suffix == ".json":
            rows = baseline.sample(baseline.load(args.model), context, args.steps, args.seed)
        else:
            rows = model.generate(args.model, context, steps=args.steps, seed=args.seed)
        score.save(args.out_score, rows)
        result = {"steps": len(rows), "score": str(args.out_score)}
    else:
        result = {"frames": audio.render_wav(score.load(args.score), args.wav, seconds=args.seconds),
                  "wav": str(args.wav)}
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
