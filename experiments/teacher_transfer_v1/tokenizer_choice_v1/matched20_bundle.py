#!/usr/bin/env python3
"""t-train.18: blind bundle of 20 clean held-out prompts x matched checkpoints (arms sqqwen/sqnemo, paired seeds).

Prompt selection is predeclared: the evalq95 questions not flagged by the pretrain scan (ids from
pretrain_scan.json), ordered by sha256(question), first 20. Answers are the existing greedy generations
(loop95-<arm><seed>/generations.jsonl); checkpoint identity is the seed's final.sha (recorded in the manifest).
"""
import argparse, hashlib, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from screen_scoring_harness import create_blind_bundle, extract_answer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", required=True, type=Path, help="dir holding loop95-<arm><seed>/")
    ap.add_argument("--evalq", required=True, type=Path)
    ap.add_argument("--scan", required=True, type=Path)
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    q = [json.loads(l)["question"] for l in a.evalq.read_text().splitlines() if l.strip()]
    bad = {int(i.split(":")[1]) for fam in json.loads(a.scan.read_text())["families"].values()
           for i in fam["protected_items_hit"] if i.startswith("evalq95:")}
    pick = sorted((i for i in range(len(q)) if i not in bad), key=lambda i: hashlib.sha256(q[i].encode()).hexdigest())[:20]
    recs = []
    for arm in ("sqqwen", "sqnemo"):
        for s in a.seeds:
            f = a.gens / f"loop95-{arm}{s}" / "generations.jsonl"
            if f.exists():
                gens = [json.loads(l) for l in f.read_text().splitlines()]
            else:  # seed 19 sqqwen came from the 400-prompt run: keep its evalq rows
                gens = [g for g in map(json.loads, (a.gens / f"loop-{arm}{s}" / "generations.jsonl").read_text().splitlines()) if g["kind"] == "evalq"]
            for i in pick:
                assert gens[i]["prompt"] == q[i]
                recs.append({"prompt_id": f"q{i}", "cluster_id": f"seed{s}", "prompt": q[i], "answer": extract_answer(gens[i]["gen"]),
                             "teacher_id": f"{arm}{s}"})
    bundle, key = create_blind_bundle(recs)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "blind_bundle.jsonl").write_text("\n".join(json.dumps(b) for b in bundle) + "\n")
    (a.out / "unblind_key.json").write_text(json.dumps(key))
    (a.out / "picked_evalq_index.json").write_text(json.dumps(pick))
    print(len(recs), "records", len(pick), "prompts")


if __name__ == "__main__":
    main()
