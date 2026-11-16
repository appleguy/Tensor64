"""Command-line interface for the experiments in the main paper."""

import argparse

from .models import MODEL_NAMES
from .quantization import CODEBOOKS, SCALES


def parser():
    p = argparse.ArgumentParser(
        description="Low-Bit N-Gram Embeddings for Language Models"
    )
    commands = p.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser(
        "prepare", help="Download and pack ClimbMix; train the tokenizer"
    )
    prepare.add_argument("--data", default="data/climbmix")
    prepare.add_argument("--train-rows", type=int, default=494144)
    prepare.add_argument("--eval-rows", type=int, default=10240)
    for command in ("train", "finetune", "evaluate"):
        sub = commands.add_parser(command)
        sub.add_argument(
            "--data", default="data/climbmix", help="Prepared dataset directory"
        )
        sub.add_argument("--output", required=True)
        sub.add_argument(
            "--bits",
            default="16" if command == "train" else "4",
            help="Bits per component, or bigram,trigram bits (e.g. 4,3)",
        )
        sub.add_argument("--codebook", choices=CODEBOOKS, default="lloyd")
        sub.add_argument("--scale", choices=SCALES, default="fitted")
        sub.add_argument("--device", default="cuda")
        sub.add_argument("--threads", type=int, default=4)
        sub.add_argument(
            "--compile", action=argparse.BooleanOptionalAction, default=True
        )
        sub.add_argument(
            "--microbatch", type=int, default=8 if command == "evaluate" else None
        )
        if command == "train":
            sub.add_argument("--model", choices=MODEL_NAMES, default="llama-31m")
            sub.add_argument(
                "--rows",
                type=int,
                default=262141,
                help="0 disables n-gram tables; 1048573 gives 1M embeddings",
            )
            sub.add_argument("--seed", type=int, default=44)
        else:
            sub.add_argument("--checkpoint", required=True)
        if command != "evaluate":
            sub.add_argument("--updates", type=int)
            sub.add_argument("--batch-rows", type=int)
            sub.add_argument("--first-row", type=int)
            sub.add_argument("--lr-factor", type=float)
        else:
            sub.add_argument(
                "--split", choices=("development", "validation"), default="validation"
            )
            sub.add_argument("--limit", type=int, help="Score only this many sequences")
            sub.add_argument(
                "--export", help="Save physically packed tables to this .pt file"
            )
    compare = commands.add_parser(
        "compare", help="Report improvement relative to paired controls"
    )
    compare.add_argument("--no-table", required=True)
    compare.add_argument("--reference", required=True)
    compare.add_argument("--compressed", required=True)
    large = commands.add_parser(
        "large", help="Evaluate DeepSeek or Qwen (separate vLLM environment)"
    )
    large.add_argument("--model", choices=("deepseek", "qwen"), required=True)
    large.add_argument(
        "--model-path", help="Local Hugging Face snapshot; downloaded if omitted"
    )
    large.add_argument(
        "--bits",
        default="4",
        help="One precision, or comma-separated bits by n-gram order",
    )
    large.add_argument(
        "--codebook", choices=("lloyd", "normal", "uniform"), default="lloyd"
    )
    large.add_argument(
        "--dataset",
        default="wikitext2",
        help="wikitext2, ptb, c4, or a comma-separated list",
    )
    large.add_argument("--split", choices=("validation", "test"), default="test")
    large.add_argument("--windows", type=int, default=64)
    large.add_argument("--sweep", help="Try every precision combination, e.g. 2,3,4,5")
    large.add_argument("--tasks", help="Comma-separated lm-evaluation-harness tasks")
    large.add_argument(
        "--limit", type=int, help="Limit downstream examples for a quick check"
    )
    large.add_argument("--tensor-parallel", type=int, default=4)
    large.add_argument("--batch-size", type=int, default=128)
    large.add_argument("--output", required=True)
    return p


def main():
    args = parser().parse_args()
    if args.command == "prepare":
        from .data import prepare

        prepare(args.data, args.train_rows, args.eval_rows)
    elif args.command in ("train", "finetune"):
        from .experiments import train

        train(args, finetune=args.command == "finetune")
    elif args.command == "evaluate":
        from .experiments import evaluate

        evaluate(args)
    elif args.command == "compare":
        from .experiments import compare

        compare(args)
    elif args.command == "large":
        from .large.evaluate import main as evaluate_large

        evaluate_large(args)


if __name__ == "__main__":
    main()
