"""Build and grade blinded N1 answer trials. One primary vote per item."""

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path

import calibration
from physical import digest, hexid, need

MODES = ("greedy", "sample")
LABELS = ("A", "B", "tie")


def read(p):
    return json.loads(Path(p).read_text())


def write(p, data):
    with Path(p).open("x") as out:
        json.dump(data, out, indent=2, ensure_ascii=False, allow_nan=False)
        out.write("\n")


def unique(rows):
    out = {r["id"]: r for r in rows}
    need(len(rows) == len(out) and all(out), "duplicate or empty trial ID")
    return out


def panels(path):
    p = unique(read(path))
    need(
        Counter(x["kind"] for x in p.values()) == {"fact": 100, "chat": 100},
        "panel strata",
    )
    need(
        len({x["prompt"].strip().lower() for x in p.values() if x["prompt"].strip()})
        == 200,
        "prompt reuse",
    )
    return p


def check_outputs(panel, doc):
    need(
        doc["panel_sha256"] == digest(panel)
        and doc["context"] == 128
        and doc["seed"] == 121919,
        "panel, seed or context",
    )
    need(
        doc["settings"]
        == {
            "max_new": 64,
            "stop_id": 0,
            "sample_temperature": 0.8,
            "sample_top_p": 0.90,
        },
        "unmatched decoding settings",
    )
    for field in (
        "checkpoint_sha256",
        "packed_export_sha256",
        "tokenizer_sha256",
        "inputs_sha256",
        "engine_sha256",
    ):
        need(hexid(doc[field]), field)
    need(type(doc["seed"]) is int, "fixed sample seed")
    p = panels(panel)
    out = unique(doc["answers"])
    need(out.keys() == p.keys(), "missing or unexpected prompts")
    for row in out.values():
        for mode in MODES:
            r = row[mode]
            need(
                isinstance(r["text"], str)
                and type(r["tokens"]) is int
                and 0 <= r["tokens"] <= 64
                and type(r["eos"]) is bool
                and (r["eos"] or r["tokens"] == 64),
                "answer record",
            )
            need(
                isinstance(r["token_ids"], list)
                and len(r["token_ids"]) == r["tokens"]
                and all(type(t) is int and 0 < t < 2048 for t in r["token_ids"]),
                "answer token IDs",
            )
            need(r["tokens"] or r["text"] == "", "nonempty text for empty answer")
    return out


def paired_settings(a, b):
    for field in (
        "seed",
        "tokenizer_sha256",
        "inputs_sha256",
        "engine_sha256",
        "settings",
    ):
        need(a[field] == b[field], "unmatched " + field)
    need(a["packed_export_sha256"] != b["packed_export_sha256"], "self comparison")


def package(panel, candidate, control, out):
    p, a, b = panels(panel), read(candidate), read(control)
    answers = [check_outputs(panel, x) for x in (a, b)]
    paired_settings(a, b)
    out = Path(out)
    out.mkdir(exist_ok=False)
    rng = random.SystemRandom()
    binding = {
        "panel": digest(panel),
        "candidate": digest(candidate),
        "control": digest(control),
        "ballots": [],
    }
    for j in range(3):
        ballots = []
        order = {}
        for mode in MODES:
            for kind in ("fact", "chat"):
                ids = [k for k, v in p.items() if v["kind"] == kind]
                rng.shuffle(ids)
                for i, k in enumerate(ids):
                    flip = i % 2
                    token = f"{rng.getrandbits(128):032x}"
                    order[token] = [mode, k, flip]
                    ballots.append(
                        {
                            "id": token,
                            "prompt": p[k]["prompt"],
                            "A": answers[flip][k][mode]["text"],
                            "B": answers[1 - flip][k][mode]["text"],
                        }
                    )
        rng.shuffle(ballots)
        file = out / f"judge{j}.json"
        write(file, ballots)
        controls, key = calibration.build(rng)
        cpath = out / f"calibration{j}.json"
        write(cpath, controls)
        binding["ballots"].append(
            {
                "sha256": digest(file),
                "order": order,
                "calibration_sha256": digest(cpath),
                "key": key,
            }
        )
    owner = []
    sample_key = {}
    for kind in ("fact", "chat"):
        ids = rng.sample([k for k, v in p.items() if v["kind"] == kind], 10)
        for j, k in enumerate(ids):
            flip = j % 2
            token = f"{rng.getrandbits(128):032x}"
            owner.append(
                {
                    "id": token,
                    "prompt": p[k]["prompt"],
                    "A": answers[flip][k]["greedy"]["text"],
                    "B": answers[1 - flip][k]["greedy"]["text"],
                }
            )
            sample_key[token] = [k, flip]
    rng.shuffle(owner)
    write(out / "owner.json", owner)
    binding["owner"] = {"order": sample_key, "sha256": digest(out / "owner.json")}
    write(out / "mapping.json", binding)


def wilson(w, n):
    if not n:
        return [0.0, 1.0]
    z = 1.959963984540054
    p = w / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [max(0.0, center - radius), min(1.0, center + radius)]


def adjudicate(votes):
    need(len(votes) == 3 and all(v in LABELS for v in votes), "invalid vote")
    return next((v for v in LABELS if votes.count(v) >= 2), "tie")


def tally(votes):
    need(all(v in LABELS for v in votes), "unknown vote")
    w, l, t = (votes.count(k) for k in LABELS)
    d = w + l
    ci = wilson(w, d)
    return {
        "wins": w,
        "losses": l,
        "ties": t,
        "decided": d,
        "ci95": ci,
        "share": w / d if d else None,
        "win": bool(d and w / d >= 0.55 and ci[0] > 0.5),
    }


def grade(panel, candidate, control, root):
    root = Path(root)
    binding = read(root / "mapping.json")
    p = panels(panel)
    a = read(candidate)
    b = read(control)
    ans = [check_outputs(panel, x) for x in (a, b)]
    paired_settings(a, b)
    for name, f in [("panel", panel), ("candidate", candidate), ("control", control)]:
        need(binding[name] == digest(f), "inputs changed after blinding")
    need(len(binding["ballots"]) == 3, "three judges required")
    judges = {}
    runs = set()
    ballot_ids = set()
    configs = set()
    dims = ("choice", "factuality", "persona", "coherence")
    votes = {(m, k, d): [] for m in MODES for k in p for d in dims}
    for j, data in enumerate(binding["ballots"]):
        path = root / f"judge{j}.json"
        ballot = unique(read(path))
        response = read(root / f"votes{j}.json")
        name, _, config = calibration.identity(response)
        need(
            name not in judges
            and config not in configs
            and response["work_id"] not in runs,
            "judge reuse",
        )
        configs.add(config)
        runs.add(response["work_id"])
        control_path = root / f"calibration{j}.json"
        cal = read(root / f"calibration-votes{j}.json")
        need(
            calibration.identity(cal) == calibration.identity(response), "changed judge"
        )
        need(
            cal["ballot_sha256"] == digest(control_path) == data["calibration_sha256"],
            "stale calibration",
        )
        judges[name] = calibration.grade(read(control_path), data["key"], cal)
        need(
            len(ballot) == 400 and ballot_ids.isdisjoint(ballot),
            "judge ballot size or reuse",
        )
        ballot_ids.update(ballot)
        need(
            Counter((m, p[k]["kind"], f) for m, k, f in data["order"].values())
            == Counter(
                {(m, g, f): 50 for m in MODES for g in ("fact", "chat") for f in (0, 1)}
            ),
            "position balance",
        )
        need(
            response["ballot_sha256"] == digest(path) == data["sha256"], "stale ballot"
        )
        choices = unique(response["ratings"])
        need(choices.keys() == ballot.keys() == data["order"].keys(), "partial ballot")
        seen = set()
        for token, (mode, k, flip) in data["order"].items():
            need(
                (mode, k) not in seen and type(flip) is int and flip in (0, 1),
                "repeated judgment",
            )
            seen.add((mode, k))
            item = ballot[token]
            need(
                set(item) == {"id", "prompt", "A", "B"}
                and item["prompt"] == p[k]["prompt"]
                and item["A"] == ans[flip][k][mode]["text"]
                and item["B"] == ans[1 - flip][k][mode]["text"],
                "pair changed",
            )
            for d in dims:
                choice = choices[token][d]
                need(choice in LABELS, "unknown judgment")
                if item["A"].strip() == item["B"].strip():
                    choice = "tie"
                if flip:
                    choice = {"A": "B", "B": "A", "tie": "tie"}[choice]
                votes[mode, k, d].append(choice)
    # Check the separately presented, unlabelled human sample too. It has
    # no weight in the automated decision.
    owner = binding["owner"]
    path = root / "owner.json"
    need(digest(path) == owner["sha256"], "stale owner sample")
    sample = unique(read(path))
    need(
        sample.keys() == owner["order"].keys()
        and ballot_ids.isdisjoint(sample)
        and len({k for k, _ in owner["order"].values()}) == len(sample) == 20,
        "owner sample size or reuse",
    )
    need(
        Counter((p[k]["kind"], flip) for k, flip in owner["order"].values())
        == Counter({(g, f): 5 for g in ("fact", "chat") for f in (0, 1)}),
        "owner sample balance",
    )
    for token, (k, flip) in owner["order"].items():
        need(
            type(flip) is int
            and sample[token]
            == {
                "id": token,
                "prompt": p[k]["prompt"],
                "A": ans[flip][k]["greedy"]["text"],
                "B": ans[1 - flip][k]["greedy"]["text"],
            },
            "owner pair changed",
        )
    need("ds4" in judges, "DS4 Max judge missing")
    stats = {}
    for mode in MODES:
        stats[mode] = {
            d: tally([adjudicate(votes[mode, k, d]) for k in p]) for d in dims
        }
        for kind in ("fact", "chat"):
            stats[mode][kind] = tally(
                [
                    adjudicate(votes[mode, k, "choice"])
                    for k in p
                    if p[k]["kind"] == kind
                ]
            )
        for i, label in enumerate(("candidate", "control")):
            rows = [v[mode] for v in ans[i].values()]
            stats[mode][label] = {
                "stopped": sum(x["eos"] for x in rows),
                "empty": sum(not x["text"].strip() for x in rows),
                "on_length": sum(24 <= x["tokens"] <= 64 for x in rows),
            }
        stats[mode]["coverage"] = all(
            stats[mode][kind]["decided"] >= 50 for kind in ("fact", "chat")
        )
        stats[mode]["identical"] = sum(
            ans[0][k][mode]["text"].strip() == ans[1][k][mode]["text"].strip()
            for k in p
        )
    primary = stats["greedy"]
    return {
        "judges": judges,
        "results": stats,
        "primary_win": primary["coverage"] and primary["choice"]["win"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("package", "grade"))
    for name in ("panel", "candidate", "control", "root"):
        parser.add_argument(name)
    a = parser.parse_args()
    if a.action == "package":
        package(a.panel, a.candidate, a.control, a.root)
    else:
        print(json.dumps(grade(a.panel, a.candidate, a.control, a.root), indent=2))
