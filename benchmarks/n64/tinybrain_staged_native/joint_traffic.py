"""Reconcile deployed V8 phase receipts with joint_placement_test expert I/O.

The reader transfers whole sectors. PI valid is the sum of requested native
bytes and useful packed payloads. Only replay SD changes with placement.
"""
import argparse
import json
from pathlib import Path


def expert_io(log, case, policy):
    """Extract one ordered series of IO tuples from the shared host replay."""
    rows = []
    for line in log.splitlines():
        if line.startswith(case + " phase "):
            prefix, options = line.split(" fixed ")
            fixed, candidate = options.split(" candidate ")
            values = fixed if policy == "fixed" else candidate
            row = tuple(int(x) for x in values.strip("()").split(","))
            if len(row) != 9 or row[0] != len(rows)+1 or row[0] != int(prefix.split()[-1]):
                raise ValueError("unordered expert I/O")
            rows.append(row)
    return rows


def reconcile(result, replay):
    phases = result["phases"]
    if (not result["physical"] or not result["ids"]["stop"] or
            len(replay) != len(phases)-1 or len(replay) != result["ids"]["steps"]+1):
        raise ValueError("need complete scored capture and matching phase series")
    out = []
    for i, p in enumerate(phases):
        x = p["projection"]
        gate = p["mix"]["packets"]
        if (p["i"] != i or (x["heads"], x["attn"]) != ((308, 384) if i else (0, 0))
                or x["d4"] + x["d6"] != 12*p["mix"]["batches"]
                or gate != 16*p["mix"]["batches"]):
            raise ValueError("unexpected deployed projection geometry")
        # Each of 12 layers has 12 Q, 4 K and 12 O bands in Q4, plus 4 V in Q8.
        shared_valid = (32000*630 + 336*28416 + 48*52224) if i else 0
        shared_padded = (307*65536 + 45568 + 336*28672 + 48*52224) if i else 0
        expert_valid = gate*28416 + x["d4"]*18944 + x["d6"]*26880
        expert_padded = gate*28672 + x["d4"]*18944 + x["d6"]*27136
        valid = p["bytes"] + shared_valid + expert_valid
        padded = p["pi_bytes"]
        if (expert_padded + shared_padded != p["direct_bytes"] or
                padded != p["sectors"]*512 or padded-p["direct_bytes"] < p["bytes"]):
            raise ValueError("PI bytes disagree with packed and native reads")
        measured = p["sd_bytes"]
        replay_sd = measured
        if i:
            index, sd_calls, sd, pi_calls, pi, fills, fill_bytes, hits, hit_bytes = replay[i-1]
            if (index != i or pi != expert_padded or pi_calls != 28*p["mix"]["batches"] or
                    sd + hit_bytes != pi or sd_calls + hits != pi_calls or
                    min(replay[i-1]) < 0 or (i == 1 and (hits or hit_bytes))
                    or (i > 1 and (fills or fill_bytes))):
                raise ValueError("expert replay does not conserve phase demand")
            prior_hits = p["resident_expert"]["hit_bytes"]
            if measured != padded - prior_hits - (shared_padded if i > 1 else 0):
                raise ValueError("SD bytes disagree with scored resident demand")
            replay_sd = measured + prior_hits - hit_bytes
        out.append(dict(phase=i, capture_sd=measured, replay_sd=replay_sd,
                        pi_padded=padded, pi_valid=valid, native_valid=p["bytes"],
                        native_padded=padded-p["direct_bytes"]))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("score", type=Path)
    parser.add_argument("log", type=Path)
    parser.add_argument("case")
    parser.add_argument("--policy", choices=["fixed", "candidate"], default="fixed")
    args = parser.parse_args()
    (capture,) = json.loads(args.score.read_text())["captures"].values()
    result = capture["result"]
    rows = reconcile(result, expert_io(args.log.read_text(), args.case, args.policy))

    def total(parts):
        return {k: sum(p[k] for p in parts) for k in rows[0] if k != "phase"}

    print(json.dumps(dict(case=args.case, policy=args.policy, rom=capture["rom"],
                          terminal=result["terminal"], ids=result["ids"], phases=rows,
                          decode=total(rows[2:]), prefill_through_stop=total(rows[1:]),
                          including_init=total(rows)), indent=2))


if __name__ == "__main__":
    main()

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79
