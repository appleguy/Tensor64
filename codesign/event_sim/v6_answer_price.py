"""Measure stock and FAST V8 SD answers. No simulated projection prices enter here.

The SD bracket is the synchronous read callback (including CPU and PI). It is
nested in the phase wall. It does not report independent wire occupancy.
"""
from scripts import tinybrain_answer_log as decoder

from .v6_stream_price import HZ

REPORT = decoder.PHASES
STOP = decoder.STOPS
COUNTERS = ("ticks", "calls", "sectors", "bytes", "read_ticks", "other_ticks")


def meter(item):
    wall, read = item["ticks"], item["sd"]
    if (item["errors"] or not 0 <= read <= wall or not 0 <= item["calls"] <= item["sectors"]
            or not item["calls"] and (read or item["sectors"])):
        raise ValueError("invalid read meter")
    size = item["sectors"] * 512
    return dict(ticks=wall, calls=item["calls"], sectors=item["sectors"], bytes=size,
                read_ticks=read, other_ticks=wall-read,
                seconds=wall/HZ, read_seconds=read/HZ, other_seconds=(wall-read)/HZ,
                effective_MB_s=size*HZ/read/1e6 if read else None)


def _reads(r, phases, fast):
    """Per-arm totals are a second view of the same callbacks in the six phases."""
    total = dict(calls=sum(p["calls"] for p in phases.values()),
                 sectors=sum(p["sectors"] for p in phases.values()),
                 sd=sum(p["read_ticks"] for p in phases.values()), errors=0)
    raw = r["reads"] if fast else {"native":total, "fast":dict.fromkeys(total, 0)}
    if (total != r["accounting"]["reads"] or set(raw) != {"native", "fast"} or
            any(sum(arm[k] for arm in raw.values()) != v for k, v in total.items())):
        raise ValueError("read arm totals differ from phase meter")
    arms = {}
    for name, arm in raw.items():
        calls, sectors, ticks = arm["calls"], arm["sectors"], arm["sd"]
        if (arm["errors"] or not 0 <= calls <= sectors or ticks < 0 or
                bool(calls) != bool(ticks) or (not calls and sectors) or
                (name == "fast" and not 2*calls <= sectors <= 256*calls)):
            raise ValueError("invalid read arm")
        arms[name] = dict(calls=calls, sectors=sectors, bytes=sectors*512, read_ticks=ticks,
                          seconds=ticks/HZ, errors=0)
    used = bool(arms["fast"]["calls"])
    if fast:
        state = r["fast"]
        if (state["available"] not in (0,1) or state["restored"] != 1 or
                state["error"] or state["denied"] or (used and not state["available"]) or
                r["fast_used"] != used or r["fast_timing_usable"] != used):
            raise ValueError("inconsistent FAST handback or activity")
    return arms, used


def answer(r, *, fast=False, whole_band=False, overlap=False, serial=False):
    """Score a decoded, provenance-checked physical b18 answer or explicit cap."""
    end, boot = r["end"], r["boot"]
    stop = end["reason"] == "stop"
    n = end["generated"]
    expected = decoder.FAST_BOOT if fast else decoder.BOOT
    terminal = decoder.FAST_END_PREFIX if fast else decoder.END_PREFIX
    if whole_band:
        if fast:
            raise ValueError("whole-band fixture uses ordinary SD")
        expected = dict(decoder.BOOT, build="tbaq28")
        terminal = decoder.Q4_END_PREFIX
    if overlap:
        expected = dict(decoder.BOOT, build="tbao28")
        terminal = decoder.OVERLAP_END_PREFIX
    if serial:
        expected = dict(decoder.BOOT, build="tbaz28")
        terminal = decoder.SERIAL_END_PREFIX
    terminal += ",".join(f"{k}={end[k]}" for k in decoder.END_FIELDS.split())
    if (r["mode"] != "sd" or end["mode"] != "sd" or r["units"] != "Count"
            or terminal != r["terminal"]
            or not r["timing_usable"] or end["ok"] != 1 or end["restored"] != 1
            or end["release"] or end["reopen"] or end["reason"] not in ("stop", "cap")
            or r["completed_sd_answer"] != stop or not 1 <= n <= 105 or (not stop and n != 105)
            or len(r["tokens"]) != n or end["positions"] != 23+n or boot != dict(expected, hz=HZ)
            or r["prompt"] != dict(id="b18", ids=list(decoder.PROMPT))):
        raise ValueError("expected a timed V8 SD run with the matching b18 fixture")
    if overlap or serial:
        decoder.validate_overlap(r["overlap"], r["phases"], serial=serial)
    phases = {name: meter(r["phases"][name]) for name in REPORT}
    reads, used = _reads(r, phases, fast)
    handback = {k:end[k] for k in ("release","reopen","restored")}
    if fast:
        handback["fast"] = r["fast"]
    choices = []
    for i, token in enumerate(r["tokens"]):
        piece = token["piece"]
        if (token["i"] != i or piece["i"] != i or not 0 <= token["id"] < decoder.VOCAB
                or not token["calls"] or not token["sd"]
                or (token["id"] in STOP) != (stop and i == n-1)
                or len(bytes.fromhex(piece["hex"])) != piece["bytes"]
                or token["id"] in STOP and (piece["bytes"] or piece["ticks"] or piece["calls"])):
            raise ValueError("inconsistent prediction order or stop")
        choices.append(dict(i=i, token=token["id"], output_hex=piece["hex"],
                            phase="prefill" if not i else "decode",
                            decision=meter(token), piece=meter(piece)))
    if ([row["token"] for row in choices] != r["ids"]
            or [len(row["output_hex"])//2 for row in choices] != r["piece_bytes"]
            or "".join(row["output_hex"] for row in choices) != r["answer_hex"]):
        raise ValueError("prediction transcript mismatch")
    totals = {"prefill": [choices[0]["decision"]],
              "decode": [row["decision"] for row in choices[1:]],
              "piece": [row["piece"] for row in choices]}
    for key, group in totals.items():
        if any(phases[key][f] != sum(m[f] for m in group)
               for f in ("ticks", "calls", "sectors", "read_ticks")):
            raise ValueError("token and phase costs differ")

    infer, wall = end["infer"], end["total"]
    gap = infer-sum(phases[k]["ticks"] for k in totals)
    outer = wall-infer-sum(phases[k]["ticks"] for k in ("mount","init","cleanup"))
    if min(gap, outer) < 0:
        raise ValueError("timing phases exceed the measured wall")
    # These are separate observed intervals. They cannot identify exact
    # per-token start offsets inside the uninstrumented gaps.
    metrics = dict(prompt_ids=23, predictions=n, later_decisions=n-1, positions=23+n,
                   natural_stop=int(stop), cap=int(not stop), fast_used=int(used),
                   matching_ids=int(r["reference"]["ids_equal"]),
                   matching_bytes=int(r["reference"]["bytes_equal"]),
                   matching_prefix=r["reference"]["equal_prefix"],
                   answer_bytes=len(r["answer_hex"])//2,
                   prompt_to_first_id_ticks=phases["prefill"]["ticks"],
                   first_piece_ticks=choices[0]["piece"]["ticks"],
                   terminal_decision_ticks=choices[-1]["decision"]["ticks"],
                   prompt_to_first_id_s=phases["prefill"]["seconds"],
                   first_piece_s=choices[0]["piece"]["seconds"],
                   inference_s=infer/HZ, total_s=wall/HZ, inference_gap_ticks=gap, outer_gap_ticks=outer,
                   read_calls=sum(v["calls"] for v in phases.values()),
                   read_ticks=sum(v["read_ticks"] for v in phases.values()),
                   read_sectors=sum(v["sectors"] for v in phases.values()),
                   read_bytes=sum(v["bytes"] for v in phases.values()),
                   read_s=sum(v["read_ticks"] for v in phases.values())/HZ,
                   inference_read_s=sum(phases[k]["read_ticks"] for k in totals)/HZ,
                   terminal_decision_s=choices[-1]["decision"]["seconds"])
    for name,arm in reads.items():
        metrics.update({name+"_"+k:v for k,v in arm.items()})
    for name,row in phases.items():
        for field in COUNTERS + ("seconds", "read_seconds", "other_seconds"):
            metrics[name+"_"+field] = row[field]
    # The printout has durations only, so do not allocate the outer/loop
    # overhead to specific decisions. Bound cold latency with both gaps.
    model = [phases[k] for k in ("init", "prefill", "decode", "piece")]
    metrics.update(model_read_calls=sum(p["calls"] for p in model),
                   model_read_bytes=sum(p["bytes"] for p in model),
                   model_read_s=sum(p["read_ticks"] for p in model)/HZ,
                   outside_read_s=(wall-metrics["read_ticks"])/HZ,
                   unassigned_s=(gap+outer)/HZ)
    elapsed = phases["mount"]["ticks"] + phases["init"]["ticks"]
    for row in choices:
        d, p = row["decision"], row["piece"]
        elapsed += d["ticks"]
        row["from_mount_to_id_s"] = [elapsed/HZ, (elapsed+gap+outer)/HZ]
        elapsed += p["ticks"]
        row["from_mount_to_piece_s"] = [elapsed/HZ, (elapsed+gap+outer)/HZ]
    metrics["cold_first_id_min_s"], metrics["cold_first_id_max_s"] = choices[0]["from_mount_to_id_s"]
    return dict(metrics=metrics, prompt=r["prompt"], choices=choices, phases=phases,
                reads=reads, handback=handback, completed_sd_answer=stop, fast_used=used,
                fast_timing_usable=used, ids=r["ids"],
                reference=r["reference"], answer_hex=r["answer_hex"], reason=end["reason"],
                infer_ticks=infer, total_ticks=wall, clock=r["clock"], terminal=r["terminal"],
                scope="Native CPU TB_V8, b18 only. First ID includes prompt and reset. "
                      "Later decisions include EOS when present. Piece decoding has its own bracket. "
                      "Total covers mount through cleanup. Report formatting and USB follow. "
                      "Read arms partition synchronous callback time already in phases. "
                      "The guest does not split each phase by arm. Other time can include "
                      "CPU work, cache, instrumentation and unmetered SDK calls. No wire separation.")


def _delta(a, b):
    return {k:a[k]-b[k] for k in COUNTERS}


def compare(stock, fast):
    """Compare two verified runs from the same input without assuming free output agreement."""
    from .v6_stream_price import score

    if (stock["target"],fast["target"]) != ("tinybrain-answer","tinybrain-answer-fast"):
        raise ValueError("expected stock then FAST answer receipts")
    a, b = score(stock), score(fast)
    if a["prompt"] != b["prompt"]:
        raise ValueError("different prompt inputs")
    decisions = []
    prefix = 0
    for i, (x, y) in enumerate(zip(a["choices"], b["choices"])):
        same_input = i == prefix
        same_id = x["token"] == y["token"]
        same_piece = x["output_hex"] == y["output_hex"]
        # A first differing ID was still predicted from exactly the same history.
        if same_input and same_id:
            prefix += 1
        decisions.append(dict(i=i, same_input=same_input, same_id=same_id, same_piece=same_piece,
                              decision=_delta(x["decision"],y["decision"]) if same_input else None,
                              piece=_delta(x["piece"],y["piece"]) if same_input and same_id and same_piece else None))
    ids_equal = a["ids"] == b["ids"]
    same_path = ids_equal and all(d["same_piece"] for d in decisions)
    phases = {k:_delta(a["phases"][k],b["phases"][k]) for k in REPORT}
    matched = same_path and b["fast_used"]
    metrics = dict(equal_prefix=prefix, same_ids=int(ids_equal), same_path=int(same_path),
                   same_bytes=int(a["answer_hex"] == b["answer_hex"]), fast_used=int(b["fast_used"]),
                   common_input_decisions=sum(d["same_input"] for d in decisions),
                   both_stopped=int(a["completed_sd_answer"] and b["completed_sd_answer"]),
                   same_prefill_traffic=int(phases["prefill"]["calls"] == phases["prefill"]["bytes"] == 0),
                   prefill_delta_ticks=phases["prefill"]["ticks"],
                   prefill_read_delta_ticks=phases["prefill"]["read_ticks"])
    if matched:
        metrics.update(total_delta_ticks=a["total_ticks"]-b["total_ticks"],
                       infer_delta_ticks=a["infer_ticks"]-b["infer_ticks"],
                       read_calls_delta=a["metrics"]["read_calls"]-b["metrics"]["read_calls"],
                       read_bytes_delta=a["metrics"]["read_bytes"]-b["metrics"]["read_bytes"],
                       read_delta_ticks=a["metrics"]["read_ticks"]-b["metrics"]["read_ticks"])
        metrics["total_saved_s"] = metrics["total_delta_ticks"]/HZ
        metrics["read_saved_s"] = metrics["read_delta_ticks"]/HZ
        metrics["outside_read_saved_s"] = (metrics["total_delta_ticks"]-metrics["read_delta_ticks"])/HZ
        metrics["model_read_saved_s"] = a["metrics"]["model_read_s"]-b["metrics"]["model_read_s"]
        for d in decisions:
            for label, field in (("decision", "ticks"), ("read", "read_ticks"), ("other", "other_ticks")):
                metrics[f"id{d['i']}_{label}_saved_s"] = d["decision"][field]/HZ
    return dict(stock=a, fast=b, metrics=metrics, matched_fast_path=matched,
                first_different_id=None if ids_equal else prefix, decisions=decisions,
                phase_deltas=phases if matched else {"prefill":phases["prefill"]},
                scope="Stock minus FAST guest. First decision includes prefill, excluding its piece. "
                      "Later decision comparisons stop after the first differing ID. Whole-run deltas "
                      "require identical IDs and pieces and observed FAST activity. Check both_stopped "
                      "separately. A matched cap compares truncated runs only.")


def calibration(pair, projection):
    """Compare model callbacks only, on a matched scored path and traffic."""
    if (projection["prompt"] != "b18" or projection["hz"] != HZ
            or projection["primary"] != "guest_316"):
        raise ValueError("expected the b18 .316 size projection")
    if not pair["matched_fast_path"] or not pair["metrics"]["both_stopped"]:
        return dict(eligible=False, reason="missing matched FAST replies through stop")
    groups = projection["groups"]
    comparison = {}
    for arm, policy in (("stock", "direct"), ("fast", "guest_316")):
        run = pair[arm]
        if not run["reference"]["ids_equal"] or not run["reference"]["bytes_equal"]:
            return dict(eligible=False, reason="off the archived b18 path")
        fast = run["reads"]["fast"]
        by_arm = groups["all"]["policy"][policy]
        if (fast["calls"] != by_arm["path_calls"].get("fast", 0)
                or fast["sectors"] != by_arm["path_sectors"].get("fast", 0)):
            return dict(eligible=False, reason=f"{arm} FAST eligibility differs")
        rows = {"init": run["phases"]["init"]}
        for i, choice in enumerate(run["choices"]):
            rows[f"decode{i}" if i else "prefill"] = choice["decision"]
            if choice["token"] not in STOP:
                rows[f"piece{i}"] = choice["piece"]
        rows["all"] = {k: sum(row[k] for row in rows.values())
                       for k in ("calls", "sectors", "read_ticks")}
        comparison[arm] = {}
        for key, row in rows.items():
            donor = groups[key]
            if any(row[k] != donor[k] for k in ("calls", "sectors")):
                return dict(eligible=False, reason=f"{arm} {key} traffic differs")
            predicted = donor["policy"][policy]["seconds"]
            measured = row["read_ticks"]/HZ
            comparison[arm][key] = dict(projected_s=predicted, measured_s=measured,
                                        residual_s=measured-predicted)
    return dict(eligible=True, **comparison,
                scope="Synchronous model reads only. Same stage totals do not establish "
                      "identical physical locations, command order or individual widths.")


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path
    import sys
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--projection", type=Path, help="optional .312 score for matched model reads")
    parser.add_argument("--html", type=Path, help="interactive per-decision resource report")
    args = parser.parse_args()
    pair = compare(*json.load(sys.stdin))
    if args.projection:
        pair["calibration"] = calibration(pair, json.loads(args.projection.read_text()))
    if args.html:
        from .v6_answer_report import render
        args.html.write_text(render(pair))
    print(json.dumps(pair, indent=2, allow_nan=False))


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.282
# FAST · paired_capture · Codex GPT-6 · 01a2bb5d-14c9-7f92-932d-752994d74ae0 · trial-dlq.12.45.24.327
