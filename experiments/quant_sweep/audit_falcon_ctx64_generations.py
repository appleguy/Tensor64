"""Recompute paired generation agreement for the archived Falcon ctx64 decision."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

PINS = {
    "fp32.gens.jsonl": "d0aa0fdd153fa1291615142ee83c3e10a1ea0945a598c359b1092fa943c6cd52",
    "fp32.items.gens.jsonl": "0e250ec2ff5c789dbccc401ff8d72b2dbc27661579a416072f7adc30dd53d9fc",
    "w8_g32_exact.gens.jsonl": "e2536ebc6fb679209ec0cb01ebddb1a8e01038ed0e9768a150b78fb7a7970f2b",
    "w8_g32_exact.items.gens.jsonl": "87bb92c33edb3b41f4659219dc8a62e0914ed3d46ccdf420de766281e220b3c4",
    "w6_g32_exact.gens.jsonl": "de1763da45cecacfde1bbf4aec1df5d4cb6081254fbe8593565a7a6730f17425",
    "w6_g32_exact.items.gens.jsonl": "26b6e67befcae51e54f5cee27be0bc63071e00fb80494c6d6978ded089f39973",
    "alloc_b4.gens.jsonl": "9e47c5790dc73750493b14e05f8f16c58735fb1f8adfefd51c757bad1a86f32c",
    "alloc_b4.items.gens.jsonl": "80926569371022b53a041583e09b025fcdfe082722edc7ad8f6fb87fc2de4ebb",
    "summary.ctx64.json": "fdfec31992ac384bb0fff485092c2c1353c8b231a97a0ed565d81000e3776b8b",
}
MODELS = ("fp32", "w8_g32_exact", "w6_g32_exact", "alloc_b4")


def load_rows(raw, key, count):
    if not raw.endswith(b"\n"):
        raise ValueError("unterminated generation archive")
    rows = [json.loads(line) for line in raw.splitlines()]
    ids = [row[key] for row in rows]
    if (len(rows) != count or len(set(ids)) != count
            or (key == "i" and any(type(k) is not int or k < 0 for k in ids))
            or (key == "id" and any(not isinstance(k, str) or not k for k in ids))):
        raise ValueError("invalid or duplicated generation keys")
    for row in rows:
        tokens = row["gen_ids"]
        if (not isinstance(tokens, list) or not 1 <= len(tokens) <= 36
                or any(type(t) is not int or not 0 <= t < 32768 for t in tokens)):
            raise ValueError("invalid generated IDs")
    return dict(zip(ids, rows, strict=True))


def compare(ref, candidate):
    if ref.keys() != candidate.keys():
        raise ValueError("prompt keys do not match FP32")
    counts, matches, prefixes, exacts = Counter(), [], [], {}
    for k, ref_row in ref.items():
        r, c = ref_row["gen_ids"], candidate[k]["gen_ids"]
        flags = [a == b for a, b in zip(r, c)]
        prefix = next((i for i, ok in enumerate(flags) if not ok), len(flags))
        match = sum(flags) / max(len(c), len(r))
        exact = r == c
        row = candidate[k]
        if row["exact"] is not exact or row["prefix"] != prefix or row["match"] != match:
            raise ValueError("saved pair metrics disagree with generated IDs")
        exacts[k] = exact
        matches.append(match)
        prefixes.append(prefix)
        counts.update(exact=int(exact), first_token_diff=int(prefix == 0),
                      strict_prefix_only=int(not exact and prefix == min(len(c), len(r))),
                      shorter=int(len(c) < len(r)), longer=int(len(c) > len(r)))
    return dict(counts, position_match=math.fsum(matches)/len(ref),
                mean_common_prefix=math.fsum(prefixes)/len(ref)), exacts


def audit(raw):
    summary = json.loads(raw["summary.ctx64.json"])
    result = {}
    for cohort, suffix, key, n, stem in (("pc", ".gens.jsonl", "i", 30, "pc"),
                                         ("heldout", ".items.gens.jsonl", "id", 100, "gen")):
        ref = load_rows(raw["fp32"+suffix], key, n)
        models, exacts = {}, {}
        for name in MODELS[1:]:
            models[name], exacts[name] = compare(ref, load_rows(raw[name+suffix], key, n))
            actual, saved = models[name], summary[name]
            if (saved[stem+"_items"] != n or saved[stem+"_exact"] != actual["exact"]
                    or not math.isclose(saved[stem+"_match"], actual["position_match"], rel_tol=0, abs_tol=1e-12)):
                raise ValueError("saved cohort summary disagrees with generated IDs")
        paired = Counter(both=0, w8_only=0, w6_only=0, neither=0)
        for k in ref:
            a, b = exacts["w8_g32_exact"][k], exacts["w6_g32_exact"][k]
            paired["both" if a and b else "w8_only" if a else "w6_only" if b else "neither"] += 1
        result[cohort] = dict(prompts=n, formats=models, w8_vs_w6_exact=dict(paired))
    return dict(scope="matched saved prompt keys; generated IDs only; not task accuracy, stop reason or ROM parity",
                sha256=PINS, cohorts=result)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    args = ap.parse_args()
    data = {}
    for name, pin in PINS.items():
        data[name] = (args.root / name).read_bytes()
        if hashlib.sha256(data[name]).hexdigest() != pin:
            ap.exit(2, f"changed ctx64 artifact: {name}\n")
    print(json.dumps(audit(data), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
