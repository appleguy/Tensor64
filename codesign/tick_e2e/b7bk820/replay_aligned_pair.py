"""Align retained physical pos190 ABBA with Tick (offline; no calibration fit)."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from statistics import mean

from codesign.tick_e2e.compare_pi_timeline import replay_phases

COUNT = 128
HZ = 46_875_000
FIRST_POSITION = 127
TRACE_POSITION = 190
TRACE_INDEX = TRACE_POSITION - FIRST_POSITION
IDENTITIES = ("model_sha256", "bank_sha256", "expected_sha256")


def load_artifact(path):
    data = path.read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def token_position(index):
    if not 0 <= index < COUNT:
        raise ValueError("decode index outside retained 128-token contract")
    pos = FIRST_POSITION + index
    return {"index": index, "position": pos, "kv_count": pos + 1}


def audit_run(result, inputs):
    if not (result["physical"] is True and result["passed"] is True
            and result["synthetic_untrained"] is False and inputs["synthetic"] is False
            and not result["errors"] and not result["mismatches"]):
        raise ValueError("run is not an exact passing real-data physical result")
    if not re.fullmatch(
        r"T64BENCH,G3_SUSTAINED_DONE,tokens=128,prompt=128,kv_positions=255,"
        r"rdram_highwater_bytes=[0-9]+,heap_peak_used_bytes=[0-9]+,transfers=[0-9]+,synthetic=0",
        result["done"],
    ):
        raise ValueError("retained runtime range does not match the sustained fixture")
    rows = result["tokens"]
    if [int(r["index"]) for r in rows] != list(range(COUNT)):
        raise ValueError("missing, duplicated or unordered decode index")
    for r in rows:
        if int(r["ticks_per_sec"]) != HZ or int(r["total_ticks"]) <= 0:
            raise ValueError("incompatible count clock or invalid elapsed ticks")
    for key in (*IDENTITIES, "rom_sha256"):
        if not re.fullmatch(r"[0-9a-f]{64}", inputs[key]):
            raise ValueError(f"invalid {key}")
    return rows


def align(runs, indices=(0, TRACE_INDEX, COUNT - 1)):
    if len(runs) != 4:
        raise ValueError("expected 4 ABBA runs")
    tapes = [audit_run(*r) for r in runs]
    pins = [r[1] for r in runs]
    a, b, c, d = [p["rom_sha256"] for p in pins]
    if a != d or b != c or a == b:
        raise ValueError("ROM digests do not form distinct ABBA arms")
    for key in IDENTITIES:
        if len({p[key] for p in pins}) != 1:
            raise ValueError(f"ABBA arms disagree on {key}")
    normalized = [[(int(r["input"]), int(r["id"]), r["crc"]) for r in rows] for rows in tapes]
    if any(x != normalized[0] for x in normalized[1:]):
        raise ValueError("ABBA emitted IDs/CRCs do not agree")
    out = []
    for idx in indices:
        position = token_position(idx)
        plain, stamped = [
            mean(int(tapes[k][idx]["total_ticks"]) for k in arm) * 1000 / HZ
            for arm in ((0, 3), (1, 2))
        ]
        out.append({**position, "plain_ms": plain, "trace_arm_ms": stamped,
                    "trace_arm_delta_pct": 100 * (stamped - plain) / plain})
    return out


def load_runs(root):
    runs, hashes = [], {}
    for arm in ("raw-1-p", "raw-2-c", "raw-3-c", "raw-4-p"):
        pair = []
        for name in ("result.json", "inputs.json"):
            record, digest = load_artifact(root / arm / name)
            pair.append(record)
            hashes[f"{arm}/{name}"] = digest
        runs.append(pair)
    return runs, hashes


def existing_model(kv, profile):
    _, state = replay_phases(False, kv, poll_mode="both", observed_pi_busy_ms=715.77,
                             group_profile=profile, cpu_events=True, cpu_op_stamps=True)
    return state["cadence_ms"]


def report(root):
    runs, hashes = load_runs(root)
    rows = align(runs)
    target = next(row for row in rows if row["index"] == TRACE_INDEX)
    predictions = {}
    for profile in ("lower", "upper"):
        modeled = existing_model(target["kv_count"], profile)
        residual = target["plain_ms"] - modeled
        predictions[profile] = {"modeled_ms": modeled, "residual_ms": residual,
                                "residual_pct": 100 * residual / target["plain_ms"]}
    return {
        "artifact_sha256": hashes,
        "scope": "physical ABBA alignment with existing r10 replay; no refit or certification",
        "axis": "decode index + 127 = runtime position; + 1 = inclusive KV count",
        "positions": rows,
        "comparison": {"decode_index": TRACE_INDEX, "target": "plain exact row, not a bin mean",
                       "profiles": predictions},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("result_root", type=Path, help="retained b-7bk820-tick-probe/p2 directory")
    args = ap.parse_args()
    print(json.dumps(report(args.result_root), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
