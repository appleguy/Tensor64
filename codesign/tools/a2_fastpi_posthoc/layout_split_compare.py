"""Code-vs-data layout split scorer (t64-codesign 2026-10-24, MEAS-PHYS only, no Tick input, no refit).
Arms (label prefix): a2c = control build; d1 = control code + .rodata/.data/.bss shifted to the fast layout (0x118 B pad, .text identical
to control); a2p = fast code AND fast data layout at control PI (binary-patched fast ROM); a2f = fast build at fast PI.
data effect = d1 - a2c; code effect (given shifted data) = a2p - d1; total layout effect = a2p - a2c.
Per-stage CPU time per token reuses layout_arm_compare.per_token (tokens 1-3, ISR time removed); wall is strict.json ms_per_decoded_token.
Usage: python3 layout_split_compare.py [--today] CASE INDEX.jsonl [INDEX.jsonl ...]   (later index lines win; only strict-passed rounds count)
--today keeps only the 2026-10-24 morning session: a2c_r4+ and a2f_r4+ (a2p and d1 are all from that session). The a2c/a2f rounds 1-3 ran earlier (10-22 and 10-24 00:0x PDT) and sit
~1.7 ms (ctrl) and ~2.7 ms (fast) per token below the same ROMs on 10-24 (day-to-day drift), so cross-day comparisons are confounded."""
import json
import re
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).parent))
from layout_arm_compare import NAMES, per_token  # noqa: E402

ARMS = ("a2c", "d1_", "a2p", "a2f")


def main():
    args = [a for a in sys.argv[1:] if a != "--today"]
    today = "--today" in sys.argv
    case = args[0]
    caps = {a: {} for a in ARMS}
    for idx in args[1:]:
        for line in Path(idx).read_text().splitlines():
            j = json.loads(line)
            for a in ARMS:
                m = re.search(r"_r(\d+)", j["label"])
                late = bool(m) and int(m.group(1)) >= 4
                if j["label"].startswith(a) and j.get("strict_passed") and not (today and a in ("a2c", "a2f") and not late):
                    caps[a][j["label"]] = j["capture"]
    res = {a: {lab: per_token(c, case) for lab, c in v.items()} for a, v in caps.items()}
    wall = {a: [json.load(open(Path(c) / "strict.json"))["cases"][case]["ms_per_decoded_token"] for c in v.values()]
            for a, v in caps.items()}
    print(f"{case}: rounds " + ", ".join(f"{a}={sorted(v)}" for a, v in caps.items()))
    print("stage      inst/tok |  ctrl  |   d1   |  a2p   |  fast  | data d1-c | code a2p-d1 | total a2p-c | per-round d1-ctrl (min..max)")
    sums = {"data": 0.0, "code": 0.0, "tot": 0.0}
    for st in sorted({s for arm in res.values() for r in arm.values() for s in r}):
        def m(arm):
            v = [r[st][0] for r in res[arm].values() if st in r]
            return mean(v) if v else float("nan")
        c, d, p, f = m("a2c"), m("d1_"), m("a2p"), m("a2f")
        n = mean([r[st][1] for arm in res.values() for r in arm.values() if st in r])
        rounds = [dr[st][0] - c for dr in res["d1_"].values() if st in dr]
        rng = f"{min(rounds):+.3f}..{max(rounds):+.3f}" if rounds else "-"
        print(f"{st:2d} {NAMES.get(st, '?'):7s} {n:7.1f} | {c:6.3f} | {d:6.3f} | {p:6.3f} | {f:6.3f} | {d-c:+9.3f} | {p-d:+11.3f} | {p-c:+11.3f} | {rng}")
        if c == c and d == d and p == p:
            sums["data"] += d - c; sums["code"] += p - d; sums["tot"] += p - c
    print(f"sum of stages: data {sums['data']:+.3f}, code {sums['code']:+.3f}, total {sums['tot']:+.3f} ms/token")
    print("wall ms/token (strict.json): " + ", ".join(f"{a} {mean(v):.2f} (n={len(v)}: " + ", ".join(f"{x:.2f}" for x in v) + ")"
                                                      for a, v in wall.items() if v))
    if wall["a2c"] and wall["d1_"] and wall["a2p"]:
        c, d, p = mean(wall["a2c"]), mean(wall["d1_"]), mean(wall["a2p"])
        print(f"wall: data d1-ctrl {d-c:+.2f}, code a2p-d1 {p-d:+.2f}, total a2p-ctrl {p-c:+.2f} ms/token")


if __name__ == "__main__":
    main()
