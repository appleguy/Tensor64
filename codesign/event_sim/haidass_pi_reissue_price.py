"""Score HPI physical receipts on stdin, optionally against .192's b39 witnesses."""
import argparse
import json
from pathlib import Path
from statistics import mean, median
import sys

from .v6_stream_price import C, HZ, deltas


TARGET = "haidass-pi-reissue"
PIN = "78e642d9cd8b1324976679c658a2ecaba987c1ebb25c12da98b65761b4ab7b5f"
SIZE = 6324224
PAIRS = ((0, 1), (2, 3), (5, 4), (6, 7), (9, 8), (10, 11), (13, 12))
WORK = ("writeback", "enqueue", "flush", "fence", "unpack")
TAIL = ("deferred_launch", "drain", "clear")
JOINT = ("launch", "work", "tail", "wall")
TERMS = JOINT + WORK + TAIL + ("poll_ticks", "issue", "issue_at", "len_at")


def validated(capture):
    """Reparse the original unsigned fields. Derived intervals are cross-checked too."""
    from scripts import run_q8_capture as runner
    log = runner.logs.haidass_pi_reissue_log
    r = capture["result"]
    if (capture.get("target") != TARGET or capture.get("state") != TARGET
            or capture.get("action") != "capture" or capture.get("phase") != "done"
            or capture.get("status") != "complete" or capture.get("evidence") != "physical-capture"
            or not capture.get("readback_verified") or not capture.get("sram_before")
            or capture["sram_before"] != capture.get("sram_after")
            or (capture.get("rom_bytes"), capture.get("rom_zhash")) != (SIZE, PIN)
            or capture.get("terminal") != log.END or not r["timing_usable"]
            or r["mode"] != "image_c" or r["terminal"] != log.END):
        raise ValueError("expected a complete physical HPI Image C receipt")
    lines = []

    def emit(tag, row):
        fields = ",".join(f"{k}={row[k]}" for k in log.KEYS[tag].split())
        lines.append(f"HPI,{tag},{fields}")

    for tag in ("IMAGE", "BOOT", "PLAN"):
        emit(tag, r[tag.lower()])
    for cut in r["cuts"]:
        emit("CUT", cut)
    for p, row in zip(r["profiles"], r["cases"], strict=True):
        emit("PROFILE", p)
        emit("CASE", row)
        emit("SP", row["sp"])
        for pi in row["pi"]:
            emit("PI", pi)
        for sample in row["samples"]:
            emit("POLL", sample)
        emit("CHECK", row["check"])
    if log.verify(lines+[r["terminal"]]) != r:
        raise ValueError("HPI derived fields disagree with the receipt")
    return r


def observation(row):
    """Keep nested status/issue observations separate from the wall partition."""
    def at(t):
        return (t-row["wall0"]) % 2**32

    polls = []
    for p in row["samples"]:
        begin, end = at(p["stamp"]), at(p["end"])
        polls.append(dict(stamp=begin, end=end, ticks=end-begin, target=row["launch"]+p["target"],
                          pi_busy=bool(p["pi"] & 3), fence_pending=not p["done"]))
    if row["arm"] == "c":
        effect = "synchronous"
    elif row["moved"]:
        effect = "reissued"
    elif polls and not polls[-1]["fence_pending"]:
        effect = "fence_returned"
    elif len(polls) < 5 or row["pi0_polled"]:
        effect = "cutoff"
    else:
        effect = "busy"
    issue, issued = row["issue_at"], row["len_at"]
    output, done = at(row["sp"]["output"]), at(row["sp"]["done"])
    result = {k: row[k] for k in ("id", "pool", "arm", "warmup", "moved", "polls") + TERMS}
    result.update(effect=effect, samples=polls, output_at=output, fence_at=done,
                  first_observed_at=row["pi0_observed"], first_observed_by_poll=row["pi0_polled"],
                  pi0_last_lower=at(row["pi"][0]["prev"]), pi1_last_lower=at(row["pi"][1]["prev"]),
                  pi1_idle_at=at(row["pi"][1]["idle"]),
                  # Distinguish reissue during the fence bracket from the
                  # same launch paid after output. The former is inside work.
                  issue_in_fence=row["issue"] if row["moved"] else 0,
                  issue_after_output=0 if row["moved"] else row["issue"],
                  after_output_to_issue=max(0, issue-output),
                  before_output_after_len=max(0, output-issued),
                  poll_to_issue=issue-polls[-1]["end"] if row["moved"] else None)
    if (sum(result[k] for k in WORK) != row["work"] or sum(result[k] for k in TAIL) != row["tail"]
            or row["launch"]+row["work"]+row["tail"] != row["wall"]
            or result["issue_after_output"]+result["after_output_to_issue"] != row["deferred_launch"]
            or result["issue_in_fence"]+row["poll_ticks"] > row["fence"]):
        raise ValueError("inconsistent HPI partition")
    return result


def prediction(reference, r, pool):
    """Use only the .192 isolated intervention, at its joint local return."""
    w = reference["witnesses"][pool]
    layout = [(q["cart"], q["dram"], q["size"]) for q in w["reads"]]
    actual = [(q["cart"], q["dest"], q["bytes"]) for q in r["cuts"] if q["pool"] == pool]
    if (reference["work"] != "trial-dlq.12.45.24.192" or reference["hz"] != HZ
            or (w["id"], w["step"], w["live"], w["command"]) != ("b39", 13, 39, "op:14.5.rsp")
            or layout != actual or any(w["weight"][k] != r["plan"][k]
                                       for k in ("codes", "scales", "act", "sums", "out", "k", "bytes"))
            or w["weight"]["rows"] != r["plan"]["outputs"]):
        raise ValueError(f"mismatched .192 site or layout for {pool}")
    result = {}
    for arm, key in (("c", "sync"), ("s", "sparse_only")):
        m = w["cases"][key]
        start, end = m["sp"]
        wall = m["joint_return"]
        result[arm] = dict(wall=wall, launch=start, work=end-start, tail=wall-end,
                           issue_at=m["pi_issue"][0], len_at=m["pi_issue"][1],
                           observed=m["observed"], polls=m["polls"])
    result["saved"] = {k: result["c"][k]-result["s"][k] for k in JOINT}
    return result


def panel(r, pool, reference):
    rows = [observation(row) for row in r["cases"] if row["pool"] == pool]
    paired = deltas(rows, TERMS, PAIRS)
    steady = [p for p in paired["pairs"] if p["included"]]
    sparse = [x for x in rows if x["arm"] == "s" and not x["warmup"]]
    polls = [p for x in sparse for p in x["samples"]]
    moves = [x for x in sparse if x["moved"]]
    arms = {arm: {k: median(x[k] for x in rows if not x["warmup"] and x["arm"] == arm)
                  for k in TERMS} for arm in "cs"}
    # Means over the same retained pairs reconcile exactly. Separate
    # component medians need not add to the median paired wall saving.
    paired["mean"] = {k: mean(x[k] for x in steady) for k in TERMS}
    m = dict(pairs=len(steady), wins=sum(x["wall"] > 0 for x in steady), moves=len(moves),
             deferred=len(sparse)-len(moves), polls=len(polls), poll_ticks=sum(p["ticks"] for p in polls),
             saved_min=paired["ranges"]["wall"][0], saved_max=paired["ranges"]["wall"][1],
             saved_ms=paired["median"]["wall"]/C, synchronous=arms["c"]["wall"], sparse=arms["s"]["wall"])
    m.update({"saved_"+k: paired["median"][k] for k in JOINT})
    # Price a sample by its observed status combination, never by assuming
    # that either hardware resource stayed active throughout the bracket.
    for pi in ("busy", "clear"):
        for fence in ("pending", "returned"):
            group = [p for p in polls if p["pi_busy"] == (pi == "busy") and p["fence_pending"] == (fence == "pending")]
            m[f"{pi}_{fence}_samples"] = len(group)
            m[f"{pi}_{fence}_ticks"] = sum(p["ticks"] for p in group)
    if polls:
        m.update(sample_median=median(p["ticks"] for p in polls), sample_max=max(p["ticks"] for p in polls))
    if moves:
        m.update(move_to_len=median(x["len_at"]-x["samples"][-1]["end"] for x in moves),
                 move_observed=median(x["samples"][-1]["stamp"] for x in moves),
                 move_until_output=median(x["before_output_after_len"] for x in moves))
    # A different observed poll number can coincide with a different
    # arm order. Preserve their joint counts before interpreting the split.
    strata = {}
    for p in steady:
        c, s = p["ids"]
        arm = next(row for row in sparse if row["id"] == s)
        key = ("cs" if c < s else "sc") + f'_{arm["effect"]}_{arm["polls"]}'
        strata.setdefault(key, []).append(p)
    by_order = {k: dict(pairs=[p["ids"] for p in group],
                        saved={t: median(p[t] for p in group) for t in JOINT})
                for k, group in strata.items()}
    for name in ("work", "fence", "unpack"):
        m[f"added_{name}_mean"] = -paired["mean"][name]
    result = dict(cases=rows, paired=paired, median=arms, by_order_effect_polls=by_order)
    if reference is not None:
        expected = prediction(reference, r, pool)
        result["prediction"] = expected
        result["residual"] = {arm: {k: arms[arm][k]-expected[arm][k] for k in JOINT+("issue_at", "len_at")}
                              for arm in "cs"}
        result["residual"]["saved"] = {k: paired["median"][k]-expected["saved"][k] for k in JOINT}
        m.update(predicted_wall_saving=expected["saved"]["wall"],
                 error_wall=result["residual"]["saved"]["wall"])
    return result, m


def score(capture, reference=None):
    r = validated(capture)
    metrics = dict(cases=len(r["cases"]), checked_words=224*len(r["cases"]), pi_bytes_per_case=57792)
    details = {}
    for pool in ("held", "split"):
        details[pool], values = panel(r, pool, reference)
        metrics.update({f"{pool}_{k}": value for k, value in values.items()})
    return dict(work="trial-dlq.12.45.24.207", evidence="physical-capture", hz=HZ,
                target=TARGET, rom_zhash=PIN, terminal=r["terminal"], metrics=metrics, details=details,
                reference=reference["work"] if reference is not None else None,
                scope="One synthetic 224 x 512 batch, b39 live 39, two next-slab cuts. No whole-turn credit.",
                estimator="Count c minus s, adjacent pairs per pool. First pair separate. Retain every deferral.",
                boundary="PI0 setup to final clear = launch + work + tail. Work includes writeback, enqueue, flush, "
                         "fence and unpack. Tail includes any deferred issue, PI1 drain and clear.",
                observations="Samples read PI then the queue fence. Both sample and moved issue are inside fence. "
                             "Pending does not establish SP execution. PI idle and fence are CPU observations. "
                             "Unpack includes invalidation. A poll-number difference can coincide with arm order.",
                comparison="Against .192 sync and sparse_only joint_return. Residual is physical minus modeled. "
                           "Component medians need not add. Means and individual pair deltas close.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, help="Haidass decode/reissue-20261228/score.json")
    args = parser.parse_args()
    ref = json.loads(args.reference.read_text()) if args.reference else None
    json.dump(score(json.load(sys.stdin), ref), sys.stdout, indent=2, allow_nan=False)
    print()


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.207
