"""Pair V8 expert-rounding answers and retain archived affine judgments."""
import argparse
import json
import subprocess
from pathlib import Path

from confirm_dense import compare
from visitor_review import affine, summarize
from weight_affine_review import collect, panel, review_set
from weight_importance import F16_BLOB, PRACTICE_SHA
from weight_review import blinded, final, labels


def check_archive(original, stats):
    """The old OUT rows have no prompt IDs. Bind them to the recorded sweep."""
    manifest = json.loads((original / "tracking-identity.json").read_bytes())
    if (manifest["study"] != "v6-128-v8-affine-experts"
            or manifest["cache"] != "f16/f16" or manifest["cap"] != 128
            or manifest["llama_cpp"] != stats["llama"]
            or manifest["model_revision"] != stats["revision"]
            or any(manifest["weights"][k] != stats["weights"][k] for k in ("Q4", "Q8"))):
        raise ValueError("Different archived affine configuration")
    for key, file, expected in (
            ("confirm.tsv", original/"confirm.tsv", manifest["hashes"]["confirm.tsv"]),
            ("confirm/sweep.json", original.parent/"confirm"/"sweep.json",
             manifest["source_hashes"]["confirm/sweep.json"])):
        if subprocess.check_output(["zhash", file], text=True).split()[0] != expected:
            raise ValueError(f"Archived {key} differs from the affine run")


def join(directory, ordinary):
    original = directory.parent / "affine-pc"
    stats = json.loads((directory/"summary.json").read_bytes())
    check_archive(original, stats)
    earlier, questions, known = collect(original)
    decisions = labels(review_set(earlier, known), json.loads((original/"grades.json").read_bytes()))
    decisions.update(known)
    sweep, _ = panel(directory.parent, "confirm")
    identity = json.loads((directory.parent/"confirm"/"sweep.json").read_bytes())
    if (stats["llama"] != identity["llama"] or stats["revision"] != identity["revision"]
            or any(stats["weights"][k] != identity["hashes"][k] for k in ("Q8","Q4"))
            or stats["weights"]["F16"] != F16_BLOB or stats["practice"] != PRACTICE_SHA
            or stats["layout"] != identity["layouts"]["V8"]
            or len(stats["tensors"]) != 30
            or any(t["matched"] != 24 for t in stats["tensors"].values())):
        raise ValueError("Cannot reuse archived affine controls")
    standard = affine(directory/"reference.tsv")
    updated = affine(directory/"weighted.tsv")
    fresh = {k: (q, r) for k, q, r in (line.split("\t") for line in ordinary.read_text().splitlines())}
    if (len(fresh) != 32 or len(sweep) != 128 or set(fresh) != standard.keys()
            or set(updated) != set(fresh) | set(sweep)):
        raise ValueError("Incomplete prompt set")
    questions.update(fresh)
    rows = {}
    for k in [*sweep, *fresh]:
        if k in sweep:
            saved = earlier[k]["arms"]["affine"]
            ids = sweep[k]["prompt"]
            base = dict(saved, input_ids=ids, prompt=len(ids), generated=len(saved["ids"]))
        else:
            base = standard[k]
        if base["input_ids"] != updated[k]["input_ids"]:
            raise ValueError(f"Changed input tokens for {k}")
        rows[k] = dict(arms=dict(reference=base, weighted=updated[k]))
        for a in rows[k]["arms"].values():
            length = a["prompt"] + a["generated"]
            if length>128 or (not a["stop"] and length!=128):
                raise ValueError(f"Changed budget for {k}")
            if not a["stop"] or not final(a):
                decisions[k, a["stop"], final(a)] = False
    return rows, questions, decisions


def report(rows, known, grades):
    judged = labels(rows, grades, known)
    judged.update(known)
    review = {k:r for k,r in rows.items() if not k.startswith("v32-")}
    fresh = {k[4:]:r for k,r in rows.items() if k.startswith("v32-")}
    decisions = {(k[4:],stop,txt):v for (k,stop,txt),v in judged.items() if k.startswith("v32-")}
    old = compare(review, judged, "reference", "weighted")
    for prefix in ("E","F"):
        for key in ("reference","weighted"):
            complete = []
            for k in review:
                if k.startswith(prefix) and k.endswith("a"):
                    pair = [review[k[:-1]+s]["arms"][key] for s in "ab"]
                    if all(judged[k[:-1]+s, arm["stop"], final(arm)] for s, arm in zip("ab",pair)):
                        complete.append(k[:-1])
            old[key][prefix+"_pairs"] = sorted(complete)
    return dict(confirm=old, ordinary=summarize(fresh, decisions))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("ordinary", type=Path)
    parser.add_argument("--grades", type=Path)
    args = parser.parse_args()
    rows, questions, known = join(args.directory, args.ordinary)
    if args.grades:
        print(json.dumps(report(rows, known, json.loads(args.grades.read_bytes())), indent=2))
    else:
        for k, slot, _, text, _ in blinded(rows, known):
            if slot == "A":
                print(k, *questions[k], sep="\t")
            print(slot, json.dumps(text, ensure_ascii=False), sep="\t")

# tensor64-training-lead · Codex GPT-6 · 01a2ac1e-73f2-7923-acfc-75a2f169345a · trial-dlq.12.53.1
