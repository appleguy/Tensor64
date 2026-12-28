"""Matched Image C rank-mix and PI observations and the Q0 admission replay.

The DMA register is first read *after* the loop in an overlap arm. Preserve its
interval. The scheduler uses only measured CPU windows, never a fabricated DMA
completion. An aligned Q0 is issued on the preceding terminal consumer.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median

from .sc64_joint_service import HZ, bounds, summary

MS = 1000 / HZ
LAYERS = 12
LAYOUTS = ("orig", "shift")
PLAN = (("pi", 4096), ("pi", 23552), ("pi", 27648), ("cpu", 0),
        ("serial", 23552), ("overlap", 23552), ("serial", 27648), ("overlap", 27648))


def decode(receipt):
    if not receipt["timing_usable"] or len(receipt["cases"]) != 64:
        raise ValueError("requires the verified 64-arm COMB result")
    rows = {}
    for i, case in enumerate(receipt["cases"]):
        block, index = divmod(i, 16)
        slot = 15-index if block % 2 else index
        layout = LAYOUTS[slot % 2]
        mode, width = PLAN[slot // 2]
        arm, span, pi = case["arm"], case["span"], case["pi"]
        if ((arm["layout"], arm["mode"], arm["bytes"], arm["pass"]) != (layout, mode, width, i)
                or not case["check"]["ok"] or bool(pi) != bool(width)):
            raise ValueError("wrong mirror or failed controls")
        lo, hi = span["combine_lo"], span["combine_hi"]
        if mode != "pi" and not span["start"] <= lo < hi <= span["end"]:
            raise ValueError("bad CPU stamp")
        row = dict(case=i, block=block, layout=layout, mode=mode, size=width,
                   elapsed=span["end"]-span["start"], cpu=hi-lo,
                   vi=[case["stamps"][k] for k in ("pre_line", "post_line")])
        if pi:
            if mode == "overlap" and not pi["launch_hi"] <= lo < hi <= pi["poll_lo"]:
                raise ValueError("overlap requires the first poll after the kernel")
            if mode == "serial" and not pi["join_hi"] <= lo:
                raise ValueError("serial control polls during compute")
            busy = bool(pi["status"] & 1)
            if not busy and pi["service"][0] != 0:
                raise ValueError("an idle first read gives no lower service bound")
            row.update(first_busy=busy, service_count=pi["service"],
                       service_MB_s=bounds(width,pi["service"]),
                       poll_wait=pi["idle_hi"]-pi["poll_lo"],
                       after_cpu=pi["join_hi"]-hi if mode == "overlap" else None)
        rows[block,layout,mode,width] = row
    return rows


def admit(source, donor, clock, cpu, tax):
    """Replace obsolete admission decisions. Add the loop slowdown exactly once."""
    results = source["results"][donor][clock]
    base = results["band/base"]
    aligned = results["band/later4k"]
    cal = source["calendar_summary"]["none"][donor]
    saved = base["policies"]["none"]
    terminal_margin = []
    tail_margin = []
    paid = 0
    layer_delta = []
    for j, w in enumerate(cal, 1):
        if not (w["layer"] == j and w["eligible"] == w["positions"]
                and w["terminal_min"] == w["terminal_max"] and w["combine_min"] == w["combine_max"]):
            raise ValueError("nonuniform calendar needs per-position replay")
        layer = base["layers"][j]
        first = aligned["layers"][j]["pieces"]
        if len(first) != 1 or first[0]["bytes"] != 27648:
            raise ValueError("unexpected aligned request")
        terminal_margin.append(w["terminal_min"]-first[0]["terminal_or_combine_min"])
        pieces = layer["pieces"]
        if len(pieces) == 1:
            continue
        if [r["bytes"] for r in pieces] != [4096,23552]:
            raise ValueError("no measured pair for these widths")
        prior = saved["layers"][j]
        old = prior["selected"].index(w["positions"])
        tail_margin.append(cpu-pieces[1]["terminal_or_combine_min"])
        if old not in (1,2) or tail_margin[-1] < 0:
            raise ValueError("requires a measured complete pair")
        # The first demand is already joined. Compare the full position with
        # that same position when both joins were paid by earlier windows.
        def elapsed(n):
            return layer["placement"][n]["body_end"] + layer["fees"][n]
        shift = elapsed(2)-elapsed(old)
        if prior["sd_retry_positions"] or prior["min_sd_slack"] <= abs(shift):
            raise ValueError("re-evaluate router visibility")
        layer_delta.append([j, old, 2, shift])
        paid += shift
    if min(terminal_margin) < 0 or len(tail_margin) != 3:
        raise ValueError("unaligned calendar")
    split = saved["mean_count"] + paid
    one = aligned["policies"]["none"]["mean_count"]
    if split-one != sum(q["pieces"][1]["issue"] + q["pieces"][1]["join"]
                       for q in base["layers"] if len(q["pieces"]) == 2):
        raise ValueError("piece fee conservation")
    old_mix = sum(x["combine_min"] for x in cal) + cal[-1]["combine_min"]
    mix_shift = LAYERS*cpu-old_mix
    tax_total = len(tail_margin)*tax
    return dict(previous_body=saved["mean_count"], old_placeholder_total=old_mix,
                layer_changes=layer_delta, admission_correction=paid,
                aligned_terminal_min_slack=min(terminal_margin), split_min_slack=min(tail_margin),
                split_body=split, aligned_body=one, within_clock_ordinary=saved["ordinary_count"],
                split_body_saving_ms=(saved["ordinary_count"]-split)*MS,
                aligned_body_saving_ms=(saved["ordinary_count"]-one)*MS,
                twelve_mix_correction=mix_shift, split_mix_contention=tax_total,
                split_correction_vs_previous_ms=(paid+mix_shift+tax_total)*MS,
                aligned_correction_vs_previous_ms=mix_shift*MS,
                aligned_vs_split_saving_ms=(split-one+tax_total)*MS)


def paired(receipt, source=None):
    rows = decode(receipt)
    metrics = dict(arms=len(rows), outputs=sum(768 for r in rows.values() if r["cpu"]),
                   pi_requests=sum(r["size"]>0 for r in rows.values()),
                   pi_bytes=sum(r["size"] for r in rows.values()))
    result = dict(units="CP0 Count unless specified. Null rate upper bound means censored.",
                  count_hz=HZ, rows=list(rows.values()), layouts={}, comparisons={}, replay={})
    for layout in LAYOUTS:
        def vals(mode, n, k="cpu"):
            return [rows[b,layout,mode,n][k] for b in range(4)]
        cpu = vals("cpu",0)
        group = dict(cpu=summary(cpu))
        metrics[layout+"_cpu_count"] = median(cpu)
        for size in (4096,23552,27648):
            name = f"{layout}_{size}"
            table = dict(pi_wall=summary(vals("pi",size,"elapsed")),
                         solo_service=vals("pi",size,"service_count"))
            group[str(size)] = table
            if size == 4096:
                continue
            tax = [a-b for a,b in zip(vals("overlap",size),cpu,strict=True)]
            saved = [a-b for a,b in zip(vals("serial",size,"elapsed"),
                                         vals("overlap",size,"elapsed"),strict=True)]
            table.update(serial=summary(vals("serial",size,"elapsed")),
                         joint=summary(vals("overlap",size,"elapsed")),
                         cpu_joint=summary(vals("overlap",size)),
                         cpu_tax=summary(tax), paired_gain=summary(saved),
                         joint_first_busy=sum(vals("overlap",size,"first_busy")),
                         post_cpu_to_join=summary(vals("overlap",size,"after_cpu")))
            metrics[name+"_cpu_tax_count"] = median(tax)
            metrics[name+"_overlap_saving_count"] = median(saved)
            metrics[name+"_joint_first_busy"] = table["joint_first_busy"]
        result["layouts"][layout] = group
        if source is not None:
            if any(group[str(n)]["joint_first_busy"] for n in (23552,27648)):
                raise ValueError("visible tail needs a separate residual price")
            result["replay"][layout] = {
                d+"/"+clock: admit(source,d,clock,median(cpu),group["23552"]["cpu_tax"]["median"])
                for d in ("resident1","resident6") for clock in ("donor","wide")}
            m = result["replay"][layout]["resident1/wide"]
            metrics[layout+"_placeholder_delta_ms"] = m["twelve_mix_correction"]*MS
            metrics[layout+"_aligned_vs_split_ms"] = m["aligned_vs_split_saving_ms"]
    for mode,size in PLAN:
        name=f"{mode}_{size}"
        group={}
        for k in ("elapsed","cpu"):
            group[k]=summary(rows[b,"orig",mode,size][k]-rows[b,"shift",mode,size][k]
                             for b in range(4))
        result["comparisons"][name]=group
    m = result["layouts"]
    metrics["shift_twelve_ms"]=(m["orig"]["cpu"]["median"]-m["shift"]["cpu"]["median"])*LAYERS*MS
    metrics["paired_shift_twelve_ms"]=result["comparisons"]["cpu_0"]["cpu"]["median"]*LAYERS*MS
    return result,metrics


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("physical",type=Path)
    root=parser.parse_args().physical
    def read(p):
        return json.loads(p.read_bytes())
    score,metrics=paired(read(root/"comparison.json"),read(root.parents[1]/"source/price.json"))
    for f,content in (("score.json",score),("tracking-metrics.json",metrics)):
        (root/f).write_text(json.dumps(content,indent=2,allow_nan=False)+"\n")
    print(json.dumps(metrics,sort_keys=True))


if __name__=="__main__":
    main()

# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.22
