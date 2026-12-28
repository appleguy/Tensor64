"""Replay the V8 packet body with signed 12-bit Q8_0 V activations on Flux."""
from argparse import ArgumentParser
import inspect
import json
from pathlib import Path
import subprocess
import sys

import v6_packet_parity_value as value
from active_experts import source


def replace_exact(text, old, new, count=1):
    if text.count(old) != count:
        raise ValueError(f"unexpected pinned quantizer text: {old!r}")
    return text.replace(old, new)


def a12_header(header):
    edits = (
        ("int8_t *codes", "int16_t *codes", 2),
        ("max_abs / 127.0f", "max_abs / 2047.0f", 1),
        ("memset(codes + first, 0, Q8_HEAD_BLOCK_COLUMNS);",
         "memset(codes + first, 0, Q8_HEAD_BLOCK_COLUMNS * sizeof *codes);", 1),
        ("exceed int8_t", "exceed the A12 range", 1),
        ("INT8_MIN", "(-2047)", 2),
        ("INT8_MAX", "2047", 2),
        ("(int8_t)rounded", "(int16_t)rounded", 1),
    )
    for old, new, count in edits:
        header = replace_exact(header, old, new, count)
    return header


def a12_reader(reader):
    pinned = source("q8_head_dot.h", value.READER)
    reader = replace_exact(value.value_reader(reader), pinned, a12_header(pinned))
    return replace_exact(reader, "static int8_t value_codes[", "static int16_t value_codes[")


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def verify_planes(output, metadata):
    if metadata != read_json(output.parent.parent / "body-planes.json"):
        raise ValueError("unexpected packet body")


def generate(prompts, output):
    if any((output / name).exists() for name in ("routes.tsv", "lengths.json")):
        raise ValueError("free tape already exists; use --render-only")
    probe = value.wire(prompts, a12_reader, value.packet_encoder())
    metadata, samples = subprocess.check_output(value.FLUX, input=probe, text=True).splitlines()
    verify_planes(output, json.loads(metadata))
    arm, rows = json.loads(samples)
    if arm != "body":
        raise ValueError("unexpected packet arm")
    tape, _ = value.check(rows, prompts)
    output.mkdir(parents=True, exist_ok=True)
    (output / "routes.tsv").write_text(tape)
    write_json(output / "lengths.json", {"v6": [row for row, _ in rows]})
    print(value.describe(rows), flush=True)


def matched(control, output, score):
    if (output / "matched.json").exists():
        raise ValueError("matched replay already exists")
    prompts, _, _, base = control
    ids = value.panel((output / "value.tsv").read_text(), read_json(output / "lengths.json")["v6"])
    histories = []
    for name, seq in base.items():
        changed = score["first_by_record"][name]["first_changed_prediction"]
        common = len(seq) if changed is None else changed + 1
        histories.append((prompts[name], [row.next_id for row in seq], ids["R" + name][1][:common]))
    codes = [value.matched_reader(transform) for transform in (value.body_reader, a12_reader)]
    helpers = (value.compile_probe, value.mixed_models, value.v8_image, value.split,
               value.differences, value.measure)
    probe = (
        "import json,os,struct,subprocess,sys\nfrom pathlib import Path\n"
        "from contextlib import contextmanager\n"
        f"IMAGE_BYTES={value.IMAGE_BYTES}\nVALUES={value.VALUES!r}\nMODEL=Path({str(value.MODEL)!r})\n"
        f"BLOB={value.BLOB!r}\nQ4={value.Q4!r}\nLAYOUTS={value.LAYOUTS!r}\n"
        + "\n".join(inspect.getsource(helper) for helper in helpers)
        + "\n" + value.packet_encoder() + f"\nmeasure({codes!r},{histories!r})\n"
    )
    metadata, samples = map(json.loads, subprocess.check_output(value.FLUX, input=probe, text=True).splitlines())
    verify_planes(output, metadata)
    if len(samples) != len(prompts):
        raise ValueError("unexpected matched record count")
    totals = value.aggregate(samples)
    if totals["n"] != score["body"]["generated"] or totals["first"] != score["body_vs_value"]["changed_first"]:
        raise ValueError("matched decision coverage changed")
    write_json(output / "matched.json", dict(history="body", records=len(samples), totals=totals,
                                             per_record=dict(zip(prompts, samples, strict=True))))
    print(totals, flush=True)


def main():
    sys.path.insert(0, str(value.HERE.parents[2]))
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("broad", type=Path)
    parser.add_argument("output", type=Path, help="a12 subdirectory of the existing value results")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--render-only", action="store_true")
    action.add_argument("--matched-only", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    if (output.parent.name, output.name) != ("value", "a12"):
        parser.error("output must end in value/a12")
    control = value.controls(args.broad, output.parent.parent)
    if not args.render_only and not args.matched_only:
        generate(control[0], output)
    score = value.report(control, output, render_ids=not args.matched_only)
    score["change"] = ("V only: signed int16 codes clamped to [-2047,2047], FP32 max_abs/2047 "
                       "per 32 columns, unchanged ordered Q8_0 weight reduction")
    write_json(output / "summary.json", score)
    print(score["body_vs_value"], flush=True)
    if args.matched_only:
        matched(control, output, score)


if __name__ == "__main__":
    main()


# Author · codex-01a2b8b2-33da-7662-b757-fa985195b01d · Codex GPT-6 · trial-dlq.12.45.24.55
