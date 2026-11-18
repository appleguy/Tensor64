"""Replay the frozen native C Engram story comparison without publishing private text."""
import argparse
from collections import Counter
import json
from math import comb
from pathlib import Path

from experiments.g2b_sft_design.retro_run.d640 import blind_tinystories_review as blind
from experiments.t64_quality.replay_d640_instruction_panel import pinned

IDENTITIES = {
    "questions": "34294a798f0ab2e28321f4b6e744c4ba3ba5f14f37aea79f3f5f612cb98b8359",
    "private-key": "4afa085b6b63a8260dfa0deb1a42d2adbf1be45086fea6d82fc21161096de0d3",
    "ratings": "e402fa06e2feeed16184357ea16404b6a285a8f4be74175d8bc1a16fe94b1f5f",
}


def report(packet, key, ratings):
    p, k, r = map(blind.index, (packet, key, ratings))
    if p.keys() != k.keys() or p.keys() != r.keys() or len(p) != 24:
        raise ValueError("wrong frozen native review cohort")
    score = blind.summarize(key, ratings)
    names = {"parent": "bypass", "continued": "on"}
    for counts in score["criteria"].values():
        counts["bypass"] = counts.pop("parent")
        counts["on"] = counts.pop("continued")
        w, l = counts["improved_pairs"], counts["regressed_pairs"]
        counts["exact_p_two_sided_discordant"] = min(1, 2*sum(comb(w+l, i) for i in range(min(w,l)+1))/2**(w+l))
    score["stop_counts"] = {names[arm]: values for arm, values in score["stop_counts"].items()}
    end_events = {arm: Counter() for arm in names.values()}
    for rid, row in k.items():
        active = row["continued_side"]
        other = "B" if active == "A" else "A"
        for arm, side in (("parent", other), ("continued", active)):
            stop = row["stop_" + arm]
            closed = r[rid][side]["complete_ending"]
            event = ("resolved_eos" if closed else "premature_eos") if stop == "eos" else stop
            end_events[names[arm]][event] += 1
    score["ending_stop_events"] = {arm: dict(events) for arm, events in end_events.items()}
    return score


def main(root):
    for name, digest in IDENTITIES.items():
        pinned(root / f"{name}.jsonl", digest)
    score = report(*(blind.read(root/f"{name}.jsonl") for name in IDENTITIES))
    score["identities"] = IDENTITIES
    score["independent_human_review"] = False
    score["scope"] = ("one Tensor64 Lead model reviewer, blind arm labels and no stops during review, "
                      "exposed 24-prompt native C development panel, not holdout, causal training comparison or console parity")
    return score


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    print(json.dumps(main(cli.parse_args().root), indent=2, sort_keys=True))
