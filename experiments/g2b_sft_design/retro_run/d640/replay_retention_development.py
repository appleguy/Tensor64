"""Run the pinned CE incumbent on exposed retention-design examples (host C only)."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import struct
import subprocess

from experiments.g2b_sft_design.templates import (
    ASSISTANT, BOS, EOS, EOT, NAMES, USER, load_tokenizer, text_ids,
)
from experiments.t64_quality.assemble_d640_mixed_q15 import file_sha, identity, pinned_json
from experiments.t64_quality.replay_d640_engram_story_panel import ARM_RECEIPT
from experiments.t64_quality.replay_d640_instruction_panel import (
    CHECKPOINT_SHA, EXPORT_SHA, TOKENIZER_SHA, jsonl, pinned, stop_for, validate_trace,
)
from .audit_story_general_retention import FAMILIES

CAP = 64
ROWS_PER_FAMILY = 4


def prepare(rows, tok):
    seen_q, seen_ids, seen_prefix = set(), set(), set()
    families = Counter()
    prepared = []
    for r in rows:
        rid, family, prompt, allowed = (r[k] for k in ("id", "family", "prompt", "allowed"))
        if (not rid or family not in FAMILIES or not prompt.strip()
                or not isinstance(allowed, list) or not allowed
                or any(not isinstance(x, str) or not x.strip() for x in allowed)):
            raise ValueError("invalid item or accepted answers")
        q = " ".join(prompt.casefold().split())
        prefix = (BOS, USER, *text_ids(tok, prompt), EOT, ASSISTANT)
        if (rid in seen_ids or q in seen_q or prefix in seen_prefix
                or len(prefix) + CAP - 1 > 256 or min(prefix[2:-2], default=-1) < len(NAMES)):
            raise ValueError("duplicate or invalid/overlong prompt")
        if any(not text_ids(tok, s) or min(text_ids(tok, s)) < len(NAMES)
               or len(text_ids(tok, s)) >= CAP for s in allowed):
            raise ValueError("invalid or overlong accepted answer")
        seen_ids.add(rid)
        seen_q.add(q)
        seen_prefix.add(prefix)
        families[family] += 1
        prepared.append((r, prefix))
    if families != {f: ROWS_PER_FAMILY for f in FAMILIES}:
        raise ValueError("wrong development family counts")
    return prepared


def exact_correct(ids, decoded, allowed):
    return (ids[-1] in (EOS, EOT) and min(ids[:-1], default=-1) >= len(NAMES)
            and decoded.strip() in {v.strip() for v in allowed})


def verified_incumbent(tokenizer, export, arms):
    pinned(tokenizer, TOKENIZER_SHA)
    executable = arms / "on" / "replay"
    proof = pinned_json(arms / "receipt.json", ARM_RECEIPT)
    binary_sha = proof["arms"]["on"]["executable_sha256"]
    pinned(executable, binary_sha)
    manifest = pinned_json(export / "manifest.json", EXPORT_SHA)
    if (manifest["checkpoint_sha256"], manifest["tokenizer_sha256"], manifest["context"]) != (
            CHECKPOINT_SHA, TOKENIZER_SHA, 256):
        raise ValueError("wrong incumbent export")
    for name, item in manifest["files"].items():
        if Path(name).name != name:
            raise ValueError("nonlocal export member")
        identity(export / name, item["bytes"], item["sha256"])
    return executable, binary_sha


def capture_native(folder, executable, export, prefix, cap, mode):
    wire, q6, trace = (folder / name for name in ("prompt.bin", "logits.q6", "trace.txt"))
    wire.write_bytes(struct.pack(f">8sIII{len(prefix)}H", b"T64PRM02", len(prefix), cap, mode, *prefix))
    result = subprocess.run([executable, export / "x5_resident.bin", wire,
                             export / "engram_kv_fused.bin", export / "engram_norms.bin",
                             export / "sol11_bank.bin", "legacy", q6],
                            env={**os.environ, "T64_G3_ASSETS": str(export)}, check=True,
                            capture_output=True, text=True, timeout=300)
    if result.stderr != "packed_calls=0\n":
        raise ValueError("unexpected C dispatch")
    trace.write_text(result.stdout)
    ids = validate_trace(result.stdout, q6, list(prefix), cap, mode)
    return ids, trace, q6


def run(panel, panel_sha, tokenizer, export, arms, out, workers, greedy=False):
    mode = int(greedy)
    if not 1 <= workers <= 4:
        raise ValueError("expected one to four host CPU workers")
    pinned(panel, panel_sha)
    executable, binary_sha = verified_incumbent(tokenizer, export, arms)
    tok = load_tokenizer(tokenizer)
    items = prepare(jsonl(panel), tok)
    out.mkdir(mode=0o700)

    def replay(item):
        i, (r, prefix) = item
        folder = out / f"{i:02d}"
        folder.mkdir()
        ids, trace, q6 = capture_native(folder, executable, export, prefix, CAP, mode)
        decoded = tok.decode([i for i in ids if i >= len(NAMES)], skip_special_tokens=True)
        return {"id": r["id"], "family": r["family"], "emitted_ids": ids, "stop": stop_for(ids),
                "decoded": decoded, "exact_terminated_correct": exact_correct(ids, decoded, r["allowed"]),
                "trace_sha256": file_sha(trace), "q6_sha256": file_sha(q6)}

    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(replay, enumerate(items)))
    tape = out / "outputs.jsonl"
    tape.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in results))
    payload = dict(panel_sha256=panel_sha, tokenizer_sha256=TOKENIZER_SHA, checkpoint_sha256=CHECKPOINT_SHA,
                   export_sha256=EXPORT_SHA, executable_sha256=binary_sha, tape_sha256=file_sha(tape),
                   sampler=f"native INT4 {'greedy' if greedy else 'T75'} signed Q6 rank", cap=CAP, items=len(results),
                   exact_terminated_correct=sum(x["exact_terminated_correct"] for x in results),
                   stops=dict(Counter(x["stop"] for x in results)), exact_correct_by_family={
                       f: sum(x["family"] == f and x["exact_terminated_correct"] for x in results)
                       for f in FAMILIES},
                   scope="Exposed task-design calibration only, not a retention or promotion panel")
    (out / "receipt.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return payload


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("panel", "tokenizer", "export", "arms", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("panel_sha")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--greedy", action="store_true")
    print(json.dumps(run(**vars(p.parse_args())), indent=2, sort_keys=True))
