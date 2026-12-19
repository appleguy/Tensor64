"""Review an N1 comparison from frozen source documents, blinded answers and two console captures."""

import argparse
import itertools
import json
import math
import sys
from pathlib import Path
from zipfile import BadZipFile

import blind
import compare
from physical import check, digest, hexid, need
from routing import evaluate
from utilization import compare_use

# The changes under test must not control which questions or documents qualify them.
PINS = {
    "panel.json": "d48b6a9f7a7fa080c2095cc007a3646518b23276d111e8a73c538b217729c1fc",
    "inputs.jsonl": "505558832d16814ce93b4c7e7822500e905f0418807f7532492d7cfba997765d",
    "tokenizer.json": "7f2324a941e383dbc766e852b9be4a3c178a5e1184935401d55bac2b916672f9",
    "doc128.npy": "3f67dee2aa6fedf923e06b4f5386b83ccc386b5584873a0e318494180e21c8cb",
    "sel_meta.npz": "deec5ca1d22308a5a33d24574a07d6412bad43ca58ad5fed26016e301d9dd062",
}
STAGES = ("float", "ptq", "qat", "console")
ARM_NAMES = ("candidate", "control")
MARGIN = 0.004
Z95 = 1.6448536269514722


def decision(
    candidate, control, delta, paired_se, blind_win, *, utilization_improved=False
):
    """Keep G1, the 1,030 ms preference and the longer quality exception distinct."""
    need(
        all(math.isfinite(v) for v in (candidate, control, delta, paired_se))
        and min(candidate, control) > 0
        and paired_se >= 0
        and type(blind_win) is bool
        and type(utilization_improved) is bool,
        "decision inputs",
    )
    upper = delta + Z95 * paired_se
    # Never let statistical uncertainty or a tiny time improvement promote a regression.
    quality_improved = upper < 0
    quality_safe = upper <= MARGIN
    quality_exception = candidate > 1000
    within_ceiling = max(candidate, control) <= 1200
    eligible = (
        within_ceiling
        and (candidate <= 1030 or utilization_improved)
        and quality_safe
        and (blind_win or (not quality_exception and quality_improved))
    )
    return {
        "eligible": eligible,
        "candidate_ms": candidate,
        "comparator_ms": control,
        "faster": candidate < control,
        "reference_speed": not quality_exception,
        "preferred_speed": candidate <= 1030,
        "within_ceiling": within_ceiling,
        "upper95": upper,
        "doc_improved": quality_improved,
        "doc_noninferior": quality_safe,
        "blind_preferred": blind_win,
        "needs_blind_win": quality_exception,
        "needs_utilization_gain": candidate > 1030,
        "utilization_improved": utilization_improved,
    }


def read(file):
    return json.loads(Path(file).read_text())


def decode_table(tokenizer):
    """Inverse ByteLevel map for the frozen no-normalizer Pebble BPE."""
    vocab = read(tokenizer)["model"]["vocab"]
    byte_order = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    inverse = {chr(i): i for i in byte_order}
    for j, b in enumerate(i for i in range(256) if i not in byte_order):
        inverse[chr(j + 256)] = b
    need(len(vocab) == 2048 and set(vocab.values()) == set(range(2048)), "vocabulary")
    return {idx: bytes(inverse[c] for c in word) for word, idx in vocab.items() if idx}


def check_text(doc, table):
    for row in doc["answers"]:
        for mode in blind.MODES:
            r = row[mode]
            raw = b"".join(table[x] for x in r["token_ids"])
            need(
                raw.decode("utf8", errors="replace") == r["text"],
                "answer differs from token IDs",
            )


def stage_scores(folder, ledger, arm):
    scores, records = {}, {}
    need(set(arm["scores"]) == set(STAGES), "incomplete or unknown stage")
    for mode in STAGES:
        file = folder / (mode + ".npz")
        declared = arm["scores"][mode]
        need(digest(file) == declared["sha256"], "changed " + mode + " score")
        meta = compare.bind_ledger(file, ledger)
        # The scorer must write these identities when producing the file. A manifest
        # that relabels an old float score as an integer replay cannot establish it.
        need(
            meta["arithmetic"] == declared["arithmetic"] == mode
            and meta["layout"] == ["256", "64", "32"]
            and hexid(meta["ckpt_sha256"])
            and meta["ckpt_sha256"] == declared["checkpoint_sha256"]
            and hexid(meta["scorer"]),
            "stage identity " + mode,
        )
        progress = meta["progress"]
        need(
            len(progress) == 4
            and all(type(v) is int and v >= 0 for v in progress)
            and type(declared["step"]) is int
            and progress[1] == declared["step"]
            and progress[1] >= arm["confirmation_updates"],
            "stage step " + mode,
        )
        if mode == "console":
            need(
                meta["packed_export_sha256"] == arm["packed_export_sha256"],
                "score export",
            )
        records[mode] = {"scorer": meta["scorer"], "progress": progress}
        scores[mode] = meta["mean_nll"]
    need(
        arm["scores"]["float"]["checkpoint_sha256"]
        == arm["scores"]["ptq"]["checkpoint_sha256"]
        and records["float"]["progress"] == records["ptq"]["progress"],
        "unmatched PTQ input",
    )
    need(
        arm["scores"]["qat"]["checkpoint_sha256"] == arm["checkpoint_sha256"]
        and records["qat"]["progress"] == records["console"]["progress"],
        "mismatched QAT export",
    )
    start = arm["confirmation_start"]
    end = records["float"]["progress"]
    need(
        len(start) == 4
        and all(type(i) is int and i >= 0 for i in start)
        and end[1] - start[1] == arm["confirmation_updates"]
        and end[3] - start[3] == arm["target_count"] > 0
        and 0 < end[3] - start[3] <= end[2] - start[2]
        and end[1] <= records["qat"]["progress"][1],
        "confirmation counters",
    )
    return scores, records


def arm_evidence(root, name, ledger, table):
    folder = root / name
    arm = read(folder / "arm.json")
    need(
        arm["role"] == name
        and arm["confirmation_updates"] >= 16384
        and type(arm["confirmation_updates"]) is int,
        "short screen or role " + name,
    )
    need(
        arm["status"] == "mature" and arm["scoring_device"] == "flux-3070",
        "unqualified checkpoint or scoring host",
    )
    for key in (
        "training_stream_sha256",
        "trainer_sha256",
        "checkpoint_sha256",
        "packed_export_sha256",
    ):
        need(hexid(arm[key]), "invalid " + key)
    actual = arm["scores"]["console"]
    need(
        actual["checkpoint_sha256"] == arm["checkpoint_sha256"]
        and actual["step"] >= arm["confirmation_updates"]
        and actual["arithmetic"] == "console"
        and actual["packed_export_sha256"] == arm["packed_export_sha256"],
        "console stage",
    )
    scores, records = stage_scores(folder, ledger, arm)
    need(digest(folder / "routing.json") == arm["routing_sha256"], "stale routing")
    stats = read(folder / "routing.json")
    routing = evaluate(stats)
    need(
        routing["checkpoint"] == arm["checkpoint_sha256"]
        and routing["step"] == actual["step"]
        and stats["doc128_w8"]["set_sha256"] == ledger["set_sha256"]
        and stats["doc128_w8"]["progress"] == records["console"]["progress"],
        "routing identity",
    )
    for mode in ("doc128_float", "doc128_w8"):
        need(
            stats[mode]["rows"] == len(ledger["targets"])
            and routing["sets"][mode]["sites"][0]["tokens"]
            == int(ledger["targets"].sum()),
            "routing panel size",
        )
    phys = check(folder, replay_logits=True)
    need(
        phys["checkpoint"] == arm["checkpoint_sha256"]
        and phys["export"] == arm["packed_export_sha256"]
        and phys["tokenizer"] == PINS["tokenizer.json"]
        and digest(folder / "rom.z64") == phys["rom"],
        "boot identity",
    )
    answer = read(folder / "answers.json")
    blind.check_outputs(root / "panel.json", answer)
    need(
        answer["checkpoint_sha256"] == phys["checkpoint"]
        and answer["packed_export_sha256"] == phys["export"]
        and answer["tokenizer_sha256"] == phys["tokenizer"]
        and answer["inputs_sha256"] == PINS["inputs.jsonl"],
        "answer provenance",
    )
    check_text(answer, table)
    return arm, {
        "scores": scores,
        "stages": records,
        "physical": phys,
        "load_pass": routing["passed"],
        "flagged": {key: value["flagged"] for key, value in routing["sets"].items()},
        "route_histogram_differences": len(routing["histogram_mismatches"]),
    }


def verify(root):
    root = Path(root)
    for key, pin in PINS.items():
        need(digest(root / key) == pin, "unexpected " + key)
    ledger = compare.directory_ledger(root / "doc128.npy", root / "sel_meta.npz")
    table = decode_table(root / "tokenizer.json")
    arms, evidence = {}, {}
    for name in ARM_NAMES:
        arms[name], evidence[name] = arm_evidence(root, name, ledger, table)
    a, b = (arms[n] for n in ARM_NAMES)
    need(
        b["comparator"] == "fastest-qualified-current-n1"
        and hexid(b["selection_record_sha256"])
        and digest(root / "selection.json") == b["selection_record_sha256"],
        "comparator record",
    )
    selection = read(root / "selection.json")
    pool = selection["pool"]
    need(
        all(
            type(row["qualified"]) is bool and hexid(row["packed_export_sha256"])
            for row in pool
        )
        and len({row["packed_export_sha256"] for row in pool}) == len(pool),
        "invalid qualification records",
    )
    valid = [row for row in pool if row["qualified"]]
    need(
        valid
        and all(
            type(row["worst_ms"]) in (float, int)
            and math.isfinite(row["worst_ms"])
            and 0 < row["worst_ms"] <= 1200
            for row in valid
        ),
        "invalid selection pool",
    )
    fastest = min(row["worst_ms"] for row in valid)
    need(
        any(
            row["packed_export_sha256"] == b["packed_export_sha256"]
            and row["worst_ms"] == fastest
            for row in valid
        )
        and math.isclose(
            fastest, evidence["control"]["physical"]["worst_ms"], abs_tol=1e-6
        ),
        "faster qualified control exists or timing mismatch",
    )
    for key in (
        "confirmation_updates",
        "confirmation_start",
        "training_stream_sha256",
        "trainer_sha256",
        "target_count",
        "seed",
    ):
        need(a[key] == b[key], "unmatched confirmation " + key)
    need(
        all(
            type(arm["target_count"]) is int
            and arm["target_count"] > 0
            and type(arm["seed"]) is int
            for arm in (a, b)
        ),
        "training match",
    )
    left, right = (evidence[key] for key in ARM_NAMES)
    need(left["stages"] == right["stages"], "different scorers or training progress")
    ca, cb = left["physical"], right["physical"]
    need(
        ca["run_id"] != cb["run_id"] and set(ca["boot_ids"]).isdisjoint(cb["boot_ids"]),
        "reused run or boot",
    )
    need(ca["workload"] == cb["workload"], "physical workload mismatch")
    times = sorted(
        (r["start_ns"], r["start_ns"] + r["elapsed_ns"])
        for arm in (ca, cb)
        for r in arm["timed_spans"].values()
    )
    need(
        all(x[1] < y[0] for x, y in itertools.pairwise(times)),
        "same console used concurrently",
    )
    use = compare_use(root, ca, cb)
    paired = compare.paired(
        root / "candidate/console.npz",
        root / "control/console.npz",
        "N1 console",
        ledger["document_id"],
    )
    grade = blind.grade(
        root / "panel.json",
        root / "candidate/answers.json",
        root / "control/answers.json",
        root / "blind",
    )
    perf = decision(
        *(evidence[k]["physical"]["worst_ms"] for k in ARM_NAMES),
        paired["diff_A_minus_B"],
        paired["paired_se"],
        grade["primary_win"],
        utilization_improved=use["improved"],
    )
    issues = []
    if not evidence["candidate"]["load_pass"]:
        issues.append("candidate doc128 routing imbalance")
    if not evidence["control"]["load_pass"]:
        issues.append("control qualification conflict")
    if perf["needs_utilization_gain"] and not use["improved"]:
        issues.append("full-machine utilization improvement unproven")
    if not perf["eligible"]:
        issues.append("quality or latency rule")
    if not grade["results"]["greedy"]["coverage"]:
        issues.append("insufficient decided answers")
    return {
        "status": "HOLD" if issues else "REVIEW",
        "reasons": issues,
        "evidence": evidence,
        "blind": grade,
        "comparison": paired,
        "decision": perf,
        "utilization": use,
        "scope": "Evidence consistency only. Independently check hardware origin, eligibility and sealed inputs.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    try:
        result = verify(args.bundle)
    except (
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        AttributeError,
        OSError,
        OverflowError,
        EOFError,
        BadZipFile,
    ) as err:
        result = {"status": "HOLD", "reasons": [str(err)]}
    print(json.dumps(result, indent=2, allow_nan=False))
    return int(result["status"] != "REVIEW")


if __name__ == "__main__":
    sys.exit(main())
