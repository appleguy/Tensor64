"""Readable, display-only names for Tensor64 training queues and run summaries.

The launcher's key is opaque. Do not replace a workflow ID or artifact path
with the return value of this module. Only use the alias table for the L1-R1
campaign, where e.g. trunk6 denotes the first fresh-data segment.
"""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

DESIGN = "r1-moe29"
DESIGN_TITLE = "R1 · 2 of 29 experts"
PART = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
PILOTS = {
    "128-to-128": "Train and evaluate at 128 tokens (control)",
    "256-to-128": "Train at 256 tokens, evaluate at 128",
    "512-to-128": "Train at 512 tokens, evaluate at 128",
    "128-overlap32-to-128": "Train at 128 with 32 tokens of overlap, evaluate at 128",
}
LEGACY = {
    "b6qat": ("finish.old-04", "Standard finish after old-data segment 4"),
    "wsdqat": ("schedule.hold-then-cool", "Hold the learning rate, then cool it"),
    "t8cool-a": ("cooldown.long-start", "Long cooldown, first stage on fresh data"),
    "t8cool-b": ("cooldown.long-finish", "Long cooldown, final stage with quantization"),
    "t9midqat": ("cooldown.short-control", "Short cooldown on the same data (control)"),
    "t8bind": ("reading.swapped-evidence", "Learn to follow changed evidence"),
    "e3": ("memory.triple-rate", "Triple the memory table learning rate"),
}
ALIASES = {"b6q": "b6qat", "wsd": "wsdqat"}
GRANULARITY = {}
for experts, width, selected, seed in (
    (29, 512, 2, 73),
    (58, 256, 4, 73),
    (116, 128, 8, 73),
    (29, 512, 2, 74),
):
    key = f"g{experts}k{selected}s{seed}"
    logical = f"r1-moe{experts}.granularity.{experts}x{width}-top{selected}.seed{seed}"
    phrase = f"R1 · {selected} of {experts} experts (width {width}) · from scratch · seed {seed}"
    if seed == 74:
        phrase += " (noise control)"
    GRANULARITY[key] = (logical, phrase)
    ALIASES["run-" + key] = key
    ALIASES[logical] = key
# Internal runner keys are intentionally small and stable. Display the same
# study and title when looking up its input, output directory or command.
for key, variant in (
    ("c128", "128-to-128"),
    ("c256", "256-to-128"),
    ("c512", "512-to-128"),
    ("co128", "128-overlap32-to-128"),
):
    for prefix in ("", "data-", "run-"):
        ALIASES[prefix + key] = f"{DESIGN}.context.{variant}"
for i in range(1, 18):
    source = "fresh" if i >= 6 else "old"
    stage = i - 5 if i >= 6 else i
    tag = f"{source}-{stage:02d}"
    text = f"{source}-data segment {stage}"
    LEGACY[f"trunk{i}"] = (f"continue.{tag}", f"Continue training on {text}")
    if i >= 5:
        LEGACY[f"t{i}qat"] = (f"finish.{tag}", f"Standard finish after {text}")
        ALIASES[f"t{i}q"] = f"t{i}qat"
for variant, title in PILOTS.items():
    name = f"context.{variant}"
    LEGACY[f"{DESIGN}.{name}"] = (name, title)


@dataclass(frozen=True)
class Label:
    run_key: str
    logical_name: str | None
    title: str

    @property
    def display(self):
        return f"{self.title}  [{self.run_key}]" if self.logical_name else self.run_key


def label(run_key, logical_name, title):
    """Construct a label without granting it any run identity."""
    parts = logical_name.split(".")
    if len(parts) == 4 and re.fullmatch(r"seed(?:0|[1-9][0-9]*)", parts[-1]):
        parts.pop()
    if len(parts) != 3 or not all(PART.fullmatch(s) for s in parts):
        raise ValueError("Use lowercase design.study.variant with an optional .seedN suffix")
    if any(not s.strip() or not s.isprintable() for s in (run_key, title)):
        raise ValueError("A printable run key and plain-language title are required")
    return Label(run_key, logical_name, title)


def lookup(run_key):
    key = ALIASES.get(run_key.lower(), run_key.lower())
    if key in GRANULARITY:
        return label(run_key, *GRANULARITY[key])
    entry = LEGACY.get(key)
    if entry is None:
        return Label(run_key, None, "Unmapped training run")
    name, phrase = entry
    return label(run_key, f"{DESIGN}.{name}", f"{DESIGN_TITLE} · {phrase}")


def queue_keys(lines):
    for line in lines:
        entry = line.partition("#")[0].split()
        if entry:
            yield entry[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*")
    parser.add_argument("--queue", type=Path, help="show job names in one existing queue file")
    parser.add_argument("--context", action="store_true", help="include the context pilot designs")
    parser.add_argument("--granularity", action="store_true", help="include the expert width study")
    parser.add_argument("--json", action="store_true", help="emit records for a dashboard or sidecar")
    parser.add_argument("--strict", action="store_true", help="flag any unmapped keys")
    args = parser.parse_args()
    keys = list(args.runs)
    if args.queue:
        keys.extend(queue_keys(args.queue.read_text(encoding="utf-8").splitlines()))
    if args.context:
        keys.extend(f"{DESIGN}.context.{key}" for key in PILOTS)
    if args.granularity:
        keys.extend(GRANULARITY)
    if not keys:
        parser.error("Specify run keys, --queue FILE, --context or --granularity")
    labels = [lookup(k) for k in keys]
    if args.json:
        print(json.dumps([asdict(x) for x in labels], ensure_ascii=False, indent=2))
    else:
        for x in labels:
            print(x.display)
    if args.strict and any(x.logical_name is None for x in labels):
        parser.error("Unmapped run keys: " + ", ".join(x.run_key for x in labels if not x.logical_name))


if __name__ == "__main__":
    main()
