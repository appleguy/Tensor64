"""Score a matched S1 export on frozen continuations and answer panels or stock ARC."""
import argparse
import json
from pathlib import Path
import sys
import time

from tokenizers import Tokenizer

from experiments.english_score import answers, decoded_prompts, likelihood
from experiments.native_lm_eval import NativeLM
from n1data.corpus import TOKENIZER_SHA
from n1data.matched import COMPASS, ENGLISH_PANELS as PANELS, SHORT_TURNS, vocabulary
from n1stack.manifest import file_sha256
from training.identity import atomic_json, atomic_write, check_arm


def prompts(folder, compass, panel):
    if file_sha256(compass) != TOKENIZER_SHA:
        raise ValueError("Expected the Compass prompt tokenizer")
    streams = {name: (folder / f"{name}.gen.txt").read_text() for name in ("reword", "q98")}
    return decoded_prompts(streams, Tokenizer.from_file(str(compass)), PANELS[panel])


def stock_arc(lm):
    """The full zero-shot protocol used by the saved controls. Keep item-level records."""
    from lm_eval import simple_evaluate
    expected = {"arc_easy": 2376, "arc_challenge": 1172}
    result = simple_evaluate(model=lm, tasks=list(expected), num_fewshot=0, log_samples=True)
    for task, count in expected.items():
        samples = result["samples"][task]
        if len(samples) != count or any(row["doc_id"] != i for i, row in enumerate(samples)):
            raise ValueError(f"Expected the full ordered {task} panel")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("arm", "l1", "stage", "out", "panels", "compass"):
        parser.add_argument("--" + name, type=Path, required=name not in ("panels", "compass"))
    parser.add_argument("--tokenizer", required=True, help="Pinned tokenizer.json, or - for a byte stream")
    parser.add_argument("--arc-only", action="store_true", help="Score ARC Easy and Challenge instead of held text")
    parser.add_argument("--transfer", type=Path, help="Short prose JSONL file or pipe")
    parser.add_argument("--transfer-sha256")
    parser.add_argument("--transfer-cap", type=int, help="Keep the original reply budget for edited prompts")
    parser.add_argument("--transfer-only", action="store_true", help="Skip previously scored English and held text")
    fit = parser.add_mutually_exclusive_group()
    fit.add_argument("--fit-readouts", action="store_true", help="Compare two small readouts on a frozen export")
    fit.add_argument("--fit-support", action="store_true", help="Fit a frozen-state answerability probe")
    args = parser.parse_args()
    if bool(args.panels) != bool(args.compass):
        parser.error("Use --panels and --compass together")
    if args.arc_only and args.panels:
        parser.error("ARC is a separate evaluation from the answer panels")
    if bool(args.transfer) != bool(args.transfer_sha256) or args.arc_only and args.transfer:
        parser.error("Use --transfer and --transfer-sha256 together, separately from ARC")
    if args.transfer_only and (not args.transfer or args.panels):
        parser.error("Use --transfer-only with a transfer stream and no other panels")
    if (args.fit_readouts or args.fit_support) and not args.transfer_only:
        parser.error("Use frozen readouts only with --transfer-only")
    if args.transfer_cap is not None and (not args.transfer_only or args.fit_readouts or args.fit_support):
        parser.error("Use --transfer-cap only for a standalone generation panel")
    arm = check_arm(args.arm)
    recipe = arm["resolved"]
    vocab = vocabulary(recipe, compass=args.transfer_only and not (args.fit_readouts or args.fit_support))
    export = args.stage / "export/model.pt"
    receipt = json.loads((args.stage / "receipt.json").read_bytes())
    if (not vocab or receipt["binding_sha"] != arm["binding_sha"]
            or file_sha256(export) != receipt["export_sha256"]):
        raise ValueError("Expected the saved export of this matched arm")
    meta = dict(run_id=arm["run_id"], step=receipt["step"], export_sha256=receipt["export_sha256"],
                tokenizer_sha256=vocab.sha256, manifest_sha256=recipe["data_sha"], precision="bf16")
    tokenizer = sys.stdin.buffer.read() if args.tokenizer == "-" else args.tokenizer
    lm = NativeLM.from_export(args.arm, args.l1, export, tokenizer, batch_size=16, compass=vocab == COMPASS)
    if args.fit_support:
        from experiments.support_probe import compare
        result = compare(lm, args.transfer.read_bytes(), args.transfer_sha256)
        atomic_json(args.out / "support.json", dict(**meta, **result))
        return
    if args.fit_readouts:
        from experiments.span_readout import compare
        result = compare(lm, args.transfer.read_bytes(), args.transfer_sha256)
        atomic_json(args.out / "readouts.json", dict(**meta, **result))
        return
    if args.arc_only:
        result = stock_arc(lm)
        result["tensor64"] = meta
        atomic_write(args.out / "full.json", json.dumps(result, default=str, allow_nan=False).encode())
        return
    if args.transfer:
        from experiments.evidence_practice import transfer_answers
        result = transfer_answers(lm, args.transfer.read_bytes(), args.transfer_sha256,
                                  fit_cap=vocab == COMPASS, cap=args.transfer_cap)
        atomic_json(args.out / "transfer.json", dict(**meta, **result))
        if args.transfer_only:
            return
    data = recipe["data"]
    if data["packing"] == SHORT_TURNS:
        from experiments.evidence_practice import panel_id
        if receipt["panel_sha256"] != panel_id(PANELS):
            raise ValueError("English panels differ from the short finish")
        meta["training_manifest_sha256"] = recipe["data_sha"]
        meta["manifest_sha256"] = data["eval_manifest_sha256"]
        root = Path(data["eval_path"])
    else:
        root = Path(data["path"])
    source = json.loads((root / "source.json").read_bytes())
    held = root / "held.jsonl"
    if source["manifest_sha256"] != meta["manifest_sha256"] or file_sha256(held) != source["held_sha256"]:
        raise ValueError("Held cases do not belong to this pack")
    records = [json.loads(line) for line in held.read_text().splitlines()]
    if len(records) != 128:
        raise ValueError("Expected all 128 held continuations")
    panels = {name: prompts(args.panels, args.compass, name) for name in PANELS} if args.panels else {}
    timing = [] if panels else None
    result = likelihood(lm, records, timing=timing)
    atomic_json(args.out / "bpb.json", dict(**meta, held_sha256=source["held_sha256"], **result))
    print(json.dumps(dict(**meta, bits_per_byte=result["bits_per_byte"], bytes=result["bytes"])), flush=True)
    if timing:
        print(json.dumps(dict(continuation_batches=timing)), flush=True)
    for name, texts in panels.items():
        start = time.perf_counter()
        rows = answers(lm, texts)
        print(json.dumps(dict(panel=name, answer_seconds=time.perf_counter() - start,
                              pieces_including_stop=sum(r["length"] for r in rows))), flush=True)
        atomic_json(args.out / f"{name}.json", dict(**meta, panel_sha256=PANELS[name][2],
                                                   cap=40, answers=rows))


if __name__ == "__main__":
    main()
