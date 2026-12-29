"""Run the frozen T1 Broad64 evaluator on the steady parent or one mix endpoint."""
import argparse
import json
from pathlib import Path
import subprocess

BASE = "274a763b650d46c50762f13b03b5cd6421bc716a6d3e3ce47856be0ea493b9d5"
ARMS = {
    "steady": ("t1.compass.steady", "compass", 10240),
    "control": ("t1.mix.control", "compass", 12288),
    "wiki8": ("t1.mix.wiki8", "wiki8", 12288),
    "span2048": ("t1.mix.span2048", "compass", 12800),
    "taper2048": ("t1.mix.taper2048", "compass", 13824),
    "span128": ("t1.mix.span128", "compass", 12800),
    "dose8": ("t1.mix.dose8", "wiki8", 12800),
    "dose16": ("t1.mix.dose16", "wiki8+8", 12800),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--device", default="cuda")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    study, mix, step = ARMS[args.arm]
    if args.arm in ("span128", "span2048") and args.step in range(step, 15872 + 1, 512):
        step = args.step
    if args.smoke and step == 12288 and args.step == 11776:
        step = 11776
    if args.step != step or (args.smoke and args.device != "cpu"):
        parser.error("Wrong endpoint step or smoke device")
    source = args.base.read_bytes()
    if subprocess.check_output(["zhash", "-"], input=source).decode().split()[0] != BASE:
        raise ValueError("Unexpected Broad64 evaluator")
    scope = {"__name__": "t1_broad64"}
    exec(compile(source, str(args.base), "exec"), scope)
    result = scope["run"](args)
    if not args.preflight:
        state = result["checkpoint"]
        if (state["study"], state["source_mix"], state["step"], state["router"]) != (study, mix, step, "layer"):
            raise ValueError("Unexpected T1 checkpoint arm")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
