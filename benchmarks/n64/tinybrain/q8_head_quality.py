"""Separate same-vector Q8 head errors from independent greedy continuations."""

import argparse
import json
from collections import defaultdict
from math import isfinite, sqrt
from pathlib import Path
from statistics import mean, median
import struct

STOP = (1, 7)


def f32(value):
    """Round the serialized gap and threshold exactly as the C probe does."""
    return struct.unpack("f", struct.pack("f", value))[0]


def streams(rows, mode):
    by_name = defaultdict(list)
    for row in rows:
        stream = by_name[row["name"]]
        if row["mode"] != mode or row["step"] != len(stream):
            raise ValueError("expected consecutive steps of one mode per prompt")
        if stream and (stream[-1]["chosen_id"] in STOP or
                       row["input"] != stream[-1]["chosen_id"]):
            raise ValueError("history does not follow the chosen tokens")
        if not isfinite(row["gap"]) or row["gap"] < 0:
            raise ValueError("expected a finite, nonnegative top-two gap")
        if mode == "matched":
            if row["native_id"] != row["chosen_id"] or row["positions"] < 1:
                raise ValueError("matched history must follow the native reference")
            if not isfinite(row["native_gap"]) or row["native_gap"] < 0:
                raise ValueError("invalid native gap")
        elif row["rescored"] == 0 and row["chosen_id"] != row["ids"][0]:
            raise ValueError("unrescored output must use the quantized winner")
        stream.append(row)
    if not by_name:
        raise ValueError("empty trace")
    return by_name


def answer(rows):
    raw = bytes.fromhex("".join(r["piece_hex"] for r in rows))
    # Byte comparison avoids hiding replacement characters or broken UTF-8.
    return raw.rsplit(b"</think>", 1)[-1]


def compare_stream(reference, trial, gap):
    first = None
    for a, b in zip(reference, trial):
        # After divergence the native_id in a free record belongs to a
        # different hidden vector. It cannot be scored against the old trace.
        if any(a[key] != b[key] for key in ("input", "native_id", "ids", "gap")):
            raise ValueError("different inputs or head scores before divergence")
        trigger = gap is not None and f32(a["gap"]) <= f32(gap)
        expected = a["rescore2_id"] if trigger else a["ids"][0]
        if b["rescored"] != (2 if trigger else 0) or b["chosen_id"] != expected:
            raise ValueError("free policy disagrees with same-input prediction")
        if a["chosen_id"] != b["chosen_id"]:
            first = a["step"]
            break
    if first is None and len(reference) != len(trial):
        raise ValueError("free generation truncated or extended on identical prefix")
    for r in trial:
        count = 2 if gap is not None and f32(r["gap"]) <= f32(gap) else 0
        if r["rescored"] != count or r["chosen_id"] not in r["ids"][:count or 1]:
            raise ValueError("invalid shortlist or trigger in free run")
    def stop(rows):
        last = rows[-1]
        if last["chosen_id"] in STOP:
            return last["step"], last["chosen_id"]
        return None

    return dict(steps=len(trial), first_difference=first, stopped=stop(trial) is not None,
                eos_changed=stop(reference) != stop(trial),
                answer_matches=answer(reference) == answer(trial),
                rescored=sum(r["rescored"] > 0 for r in trial))


def quality(matched, free, rescued, gap):
    if not isfinite(gap) or gap < 0:
        raise ValueError("invalid threshold")
    native = streams(matched, "matched")
    flips = [{k: row[k] for k in ("name", "step", "native_id", "native_gap", "ids",
                                  "gap", "native_rank", "rescore2_id", "rescore4_id")}
             for row in matched if row["native_id"] != row["ids"][0]]
    positions = sum(r["positions"] for r in matched)
    metrics = dict(prompts=len(native), decisions=len(matched), positions=positions,
                   steady_steps=len(matched) - len(native), logits=len(matched) * 32000,
                   q8_changes=len(flips), max_native_rank=max(r["native_rank"] for r in matched),
                   max_abs_error=max(r["max_error"] for r in matched),
                   rms_logit_error=sqrt(mean(r["rms"]**2 for r in matched)),
                   median_native_gap=median(r["native_gap"] for r in matched),
                   median_q8_gap=median(r["gap"] for r in matched))
    details = {name: {"native_steps": len(rows)} for name, rows in native.items()}
    for key, rows, limit in (("raw", free, None), ("gap2", rescued, gap)):
        candidate = streams(rows, "free")
        if native.keys() != candidate.keys():
            raise ValueError("different prompt sets")
        for name, reference in native.items():
            details[name][key] = compare_stream(reference, candidate[name], limit)
        results = [d[key] for d in details.values()]
        metrics[key + "_decisions"] = len(rows)
        metrics[key + "_rescored"] = sum(r["rescored"] for r in results)
        metrics[key + "_streams_changed"] = sum(r["first_difference"] is not None for r in results)
        metrics[key + "_answers_changed"] = sum(not r["answer_matches"] for r in results)
        metrics[key + "_stopped"] = sum(r["stopped"] for r in results)
        metrics[key + "_eos_changed"] = sum(r["eos_changed"] for r in results)
    return {"gap": gap, "metrics": metrics, "same_input_flips": flips, "free": details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("matched", "raw", "rescored"):
        parser.add_argument(name, type=Path, help="JSON array from q8_head_probe")
    parser.add_argument("--gap", type=float, required=True)
    args = parser.parse_args()
    runs = [json.loads(p.read_text()) for p in (args.matched, args.raw, args.rescored)]
    print(json.dumps(quality(*runs, args.gap), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
