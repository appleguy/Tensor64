"""Measure one native V8 SD answer. No simulated projection prices enter here.

The SD bracket is the synchronous libcart call (including CPU and PI). It is
nested in the phase wall. It does not report independent wire occupancy.
"""
from .v6_stream_price import HZ

REPORT = ("mount", "init", "prefill", "decode", "piece", "cleanup")
STOP = (1, 7)


def meter(item):
    wall, read = item["ticks"], item["sd"]
    if item["errors"] or not 0 <= read <= wall or not 0 <= item["calls"] <= item["sectors"]:
        raise ValueError("invalid read meter")
    size = item["sectors"] * 512
    return dict(ticks=wall, calls=item["calls"], sectors=item["sectors"], bytes=size,
                read_ticks=read, other_ticks=wall-read,
                seconds=wall/HZ, read_seconds=read/HZ, other_seconds=(wall-read)/HZ,
                effective_MB_s=size*HZ/read/1e6 if read else None)


def answer(r):
    """Score a decoded, provenance-checked physical b18 answer or explicit cap."""
    end, boot = r["end"], r["boot"]
    stop = end["reason"] == "stop"
    n = end["generated"]
    if (r["mode"] != "sd" or end["mode"] != "sd" or boot["hz"] != HZ
            or not r["timing_usable"] or not end["ok"] or not end["restored"]
            or end["release"] or end["reopen"] or end["reason"] not in ("stop", "cap")
            or r["completed_sd_answer"] != stop or not 1 <= n <= 105 or (not stop and n != 105)
            or len(r["tokens"]) != n or end["positions"] != 23+n or boot["context"] != 128
            or boot["prompt"] != 23 or boot["model_bytes"] != 239386336
            or boot["build"] != "tbans28" or r["prompt"]["id"] != "b18"):
        raise ValueError("expected a timed native V8 SD run")
    phases = {name: meter(r["phases"][name]) for name in REPORT}
    choices = []
    for i, token in enumerate(r["tokens"]):
        piece = token["piece"]
        if (token["i"] != i or piece["i"] != i
                or (token["id"] in STOP) != (stop and i == n-1)):
            raise ValueError("inconsistent prediction order or stop")
        choices.append(dict(i=i, token=token["id"], output_hex=piece["hex"],
                            phase="prefill" if not i else "decode",
                            decision=meter(token), piece=meter(piece)))
    if ([row["token"] for row in choices] != r["ids"]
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
                   natural_stop=int(stop), matching_ids=int(r["reference"]["ids_equal"]),
                   matching_bytes=int(r["reference"]["bytes_equal"]),
                   matching_prefix=r["reference"]["equal_prefix"],
                   answer_bytes=len(r["answer_hex"])//2,
                   prompt_to_first_id_s=phases["prefill"]["seconds"],
                   first_piece_s=choices[0]["piece"]["seconds"],
                   inference_s=infer/HZ, total_s=wall/HZ, inference_gap_ticks=gap, outer_gap_ticks=outer,
                   read_calls=sum(v["calls"] for v in phases.values()),
                   read_bytes=sum(v["bytes"] for v in phases.values()),
                   read_s=sum(v["read_ticks"] for v in phases.values())/HZ,
                   inference_read_s=sum(phases[k]["read_ticks"] for k in totals)/HZ,
                   terminal_decision_s=choices[-1]["decision"]["seconds"])
    for name,row in phases.items():
        for field in ("calls", "bytes", "seconds", "read_seconds", "other_seconds"):
            metrics[name+"_"+field] = row[field]
    return dict(metrics=metrics, prompt=r["prompt"], choices=choices, phases=phases,
                reference=r["reference"], answer_hex=r["answer_hex"], reason=end["reason"],
                infer_ticks=infer, total_ticks=wall, clock=r["clock"], terminal=r["terminal"],
                scope="Native CPU TB_V8, b18 only. First ID includes prompt and reset. "
                      "Later decisions include EOS when present. Piece decoding has its own bracket. "
                      "Total covers model open through cleanup. Report formatting and USB follow. "
                      "Read time includes synchronous libcart overhead. Other time can include "
                      "CPU work, cache, instrumentation and unmetered SDK calls. No wire separation.")


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.282
