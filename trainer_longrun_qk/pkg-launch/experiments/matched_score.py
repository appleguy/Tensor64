"""Score a matched S1 export on frozen byte continuations and optional answer panels."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

from tokenizers import Tokenizer

from experiments.native_lm_eval import NativeLM
from n1data.corpus import TOKENIZER_SHA
from n1data.matched import vocabulary
from n1stack.manifest import file_sha256
from training.identity import atomic_json, check_arm


PANELS = {
    "primary": (1, 0, "a9cc05003f463381494bebe860b17a9083aa0c104b29bbc19351631362efc846"),
    "held": (2, 1, "171d3eb3762de04ddba1f157054c460ae9ae850e6dcae5d4efb54e1f146222e6"),
}


def prompts(folder, compass, panel):
    """Recover the same plain strings from the old prompt-only ID files, in order."""
    reword, everyday, digest = PANELS[panel]
    ids = []
    for name, stride, start in (("reword", 3, reword), ("q98", 5, everyday)):
        for line in (folder / f"{name}.gen.txt").read_text().splitlines()[start::stride]:
            _, size, *tokens = map(int, line.split())
            if len(tokens) != size:
                raise ValueError("Prompt token count differs")
            ids.append(tokens)
    packed = "".join(f"40 {len(row)} {' '.join(map(str, row))}\n" for row in ids).encode()
    if len(ids) != 317 or subprocess.check_output(["zhash", "-"], input=packed).decode().split()[0] != digest:
        raise ValueError(f"Wrong {panel} prompt selection or order")
    if file_sha256(compass) != TOKENIZER_SHA:
        raise ValueError("Expected the Compass prompt tokenizer")
    decoder = Tokenizer.from_file(str(compass))
    return [decoder.decode(row, skip_special_tokens=False) for row in ids]


def answers(lm, texts):
    replies = lm.first_line(texts, cap=40)
    for i, row in enumerate(replies):
        row.update(id=i, length=len(row["tokens"]) + int(row["stop"] is not None))
    return replies


def likelihood(lm, records):
    """Sum conditional bits over the exact continuation bytes. Do not score the context or EOS."""
    requests, rows = [], []
    for record in records:
        context, continuation = record["context"], record["continuation"]
        prefix = lm.tok_encode(context)
        joined = lm.tok_encode(context + continuation)
        tail = joined[len(prefix):]
        if not prefix or not tail or joined[:len(prefix)] != prefix or len(joined) - 1 > lm.max_length:
            raise ValueError("A held context is empty, split inside a token or would require truncation")
        if lm.tokenizer.decode(joined, skip_special_tokens=False) != context + continuation:
            raise ValueError("Held text did not round-trip")
        requests.append((None, prefix, tail))
        rows.append(dict(doc=record["doc"], start=record["start"], end=record["end"],
                         bytes=len(continuation.encode("utf-8")), pieces=len(tail)))
    for row, (logp, _) in zip(rows, lm._loglikelihood_tokens(requests), strict=True):
        row["bits"] = -logp / math.log(2)
    size = sum(row["bytes"] for row in rows)
    return dict(records=rows, bytes=size, bits_per_byte=math.fsum(row["bits"] for row in rows) / size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("arm", "l1", "stage", "out", "panels", "compass"):
        parser.add_argument("--" + name, type=Path, required=name not in ("panels", "compass"))
    parser.add_argument("--tokenizer", required=True, help="Pinned tokenizer.json, or - for a byte stream")
    args = parser.parse_args()
    if bool(args.panels) != bool(args.compass):
        parser.error("Use --panels and --compass together")
    arm = check_arm(args.arm)
    recipe = arm["resolved"]
    vocab = vocabulary(recipe)
    export = args.stage / "export/model.pt"
    receipt = json.loads((args.stage / "receipt.json").read_bytes())
    if (not vocab or receipt["binding_sha"] != arm["binding_sha"]
            or file_sha256(export) != receipt["export_sha256"]):
        raise ValueError("Expected the saved export of this matched arm")
    root = Path(recipe["data"]["path"])
    source = json.loads((root / "source.json").read_bytes())
    held = root / "held.jsonl"
    if source["manifest_sha256"] != recipe["data_sha"] or file_sha256(held) != source["held_sha256"]:
        raise ValueError("Held cases do not belong to this pack")
    records = [json.loads(line) for line in held.read_text().splitlines()]
    if len(records) != 128:
        raise ValueError("Expected all 128 held continuations")
    panels = {name: prompts(args.panels, args.compass, name) for name in PANELS} if args.panels else {}
    meta = dict(run_id=arm["run_id"], step=receipt["step"], export_sha256=receipt["export_sha256"],
                tokenizer_sha256=vocab.sha256, manifest_sha256=recipe["data_sha"], precision="bf16")
    tokenizer = sys.stdin.buffer.read() if args.tokenizer == "-" else args.tokenizer
    lm = NativeLM.from_export(args.arm, args.l1, export, tokenizer, batch_size=16)
    result = likelihood(lm, records)
    atomic_json(args.out / "bpb.json", dict(**meta, held_sha256=source["held_sha256"], **result))
    print(json.dumps(dict(**meta, bits_per_byte=result["bits_per_byte"], bytes=result["bytes"])), flush=True)
    for name, texts in panels.items():
        rows = answers(lm, texts)
        atomic_json(args.out / f"{name}.json", dict(**meta, panel_sha256=PANELS[name][2],
                                                   cap=40, answers=rows))


if __name__ == "__main__":
    main()
