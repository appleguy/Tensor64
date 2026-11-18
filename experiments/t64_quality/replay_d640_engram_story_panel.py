"""Replay the 24 prior Engram story prompts against the exact retained native INT4 arm pair."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import struct
import subprocess

from experiments.g2b_sft_design.retro_run.d640.eval_tinystories_continuation import CAP, PANEL, VALIDATION, prompts
from experiments.g2b_sft_design.templates import NAMES, load_tokenizer
from experiments.t64_quality.assemble_d640_mixed_q15 import file_sha, identity, pinned_json
from experiments.t64_quality.replay_d640_instruction_panel import (
    CHECKPOINT_SHA, EXPORT_SHA, TOKENIZER_SHA, jsonl, pinned, stop_for, validate_trace,
)

ARM_RECEIPT = "9612a3a6172723d6d16f870e043842b378962ddbf160ed8ae28f358afaff2436"


def validate_pair(on_trace, bypass_trace):
    on, bypass = ([line.split() for line in text.splitlines()] for text in (on_trace, bypass_trace))
    if on[0][5:7] != bypass[0][5:7]:
        raise ValueError("Engram K/V differed at the initial shared prefix")
    if not any(row[4] != row[7] for row in on) or any(row[4] != row[7] for row in bypass):
        raise ValueError("Engram intervention receipt mismatch")


def replay(export, executable, prefix, path):
    q6, trace = path / "logits.q6", path / "trace.txt"
    run = subprocess.run([executable, export / "x5_resident.bin", path.parent / "prompt.bin",
                          export / "engram_kv_fused.bin", export / "engram_norms.bin",
                          export / "sol11_bank.bin", "legacy", q6],
                         env={**os.environ, "T64_G3_ASSETS": str(export)},
                         check=True, timeout=600, text=True, capture_output=True)
    if run.stderr != "packed_calls=0\n":
        raise ValueError("wrong C dispatch")
    trace.write_text(run.stdout)
    ids = validate_trace(run.stdout, q6, prefix, CAP, 0)
    return ids, run.stdout, file_sha(trace), file_sha(q6)


def run(export, arms, panel, references, tokenizer, out, workers):
    if not 1 <= workers <= 4:
        raise ValueError("expected one to four CPU workers")
    for path, sha in ((panel, PANEL), (references, VALIDATION), (tokenizer, TOKENIZER_SHA)):
        pinned(path, sha)
    proof = pinned_json(arms / "receipt.json", ARM_RECEIPT)
    manifest = pinned_json(export / "manifest.json", EXPORT_SHA)
    if (proof["checkpoint_sha256"], proof["export_sha256"],
        manifest["checkpoint_sha256"], manifest["tokenizer_sha256"], manifest["context"]) != (
           CHECKPOINT_SHA, EXPORT_SHA, CHECKPOINT_SHA, TOKENIZER_SHA, 256):
        raise ValueError("checkpoint or export identity mismatch")
    for name, item in manifest["files"].items():
        if Path(name).name != name:
            raise ValueError("invalid export member")
        identity(export / name, item["bytes"], item["sha256"])
    labels = ("on", "bypass")
    for arm in labels:
        pinned(arms / arm / "replay", proof["arms"][arm]["executable_sha256"])
    tok = load_tokenizer(tokenizer)
    rows = jsonl(panel)
    prefixes = prompts(rows, jsonl(references), tok)
    if len(rows) != 24:
        raise ValueError("wrong archived Engram story panel size")
    out.mkdir(mode=0o700)

    def compare(item):
        i, (row, prefix) = item
        here = out / f"{i:03d}"
        here.mkdir()
        wire = here / "prompt.bin"
        wire.write_bytes(struct.pack(f">8sIII{len(prefix)}H", b"T64PRM02", len(prefix), CAP, 0, *prefix))
        data, traces = {}, {}
        for arm in labels:
            location = here / arm
            location.mkdir()
            emitted, traces[arm], trace_sha, q6_sha = replay(export, arms / arm / "replay", prefix, location)
            data[arm] = dict(id=row["id"], prompt=row["prompt"], ids=emitted, stop=stop_for(emitted),
                             text=tok.decode([x for x in emitted if x >= len(NAMES)], skip_special_tokens=True),
                             trace_sha256=trace_sha, q6_sha256=q6_sha)
        validate_pair(traces["on"], traces["bypass"])
        return data

    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(compare, enumerate(zip(rows, prefixes, strict=True))))
    receipt = dict(checkpoint_sha256=CHECKPOINT_SHA, export_sha256=EXPORT_SHA, arms_sha256=ARM_RECEIPT,
                   panel_sha256=PANEL, validation_sha256=VALIDATION, tokenizer_sha256=TOKENIZER_SHA,
                   cap=CAP, sampler="native INT4 T75 / independent signed Q6 rank", matched_pairs=len(results),
                   identical_id_pairs=sum(row["on"]["ids"] == row["bypass"]["ids"] for row in results),
                   quality_rated=False, arms={})
    for arm in labels:
        path = out / (arm + ".jsonl")
        path.write_text("".join(json.dumps(item[arm], ensure_ascii=False) + "\n" for item in results))
        receipt["arms"][arm] = dict(file_sha256=file_sha(path), stops=dict(Counter(r[arm]["stop"] for r in results)))
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("export", "arms", "panel", "references", "tokenizer", "out"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--workers", type=int, default=3)
    run(**vars(cli.parse_args()))
