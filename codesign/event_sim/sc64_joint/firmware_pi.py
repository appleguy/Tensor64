"""Match native PI intervals to synthetic register/PI traffic on Image C pins.

The guest clocks stages in Count. The model records 100 MHz ticks. Exclude
the arm and restore PIOs from the pin comparison, just as the native guest
does in pi_wait. Only the two staged arms have inside-call timestamps.
"""
import argparse
import json
from pathlib import Path
from statistics import mean

from scripts.tinybrain_staging_log import verify_fast, FAST_PREFIX

from .firmware_read import check_transfer, FIELDS, FIRST
from .ledger import check
from .replay_score import records
from .run import read_log

BUS = "case offset arm lat pwd pgs rls pages pause entry span exit low words".split()
TIMING = {"d": (5, 12, 15, 2), "s": (64, 18, 7, 3), "f": (40, 0, 15, 0)}
COUNT_US = 46.875
TICK_US = 100


def check_bus(row, arm, job, pause):
    timing = tuple(row[k] for k in ("lat", "pwd", "pgs", "rls"))
    check(timing == TIMING[arm] and row["arm"] == "dsf".index(arm), "wrong PI profile")
    check(row["case"] == job["case"] and row["offset"] == job["offset"]
          and row["words"] == job["seen"] and row["pause"] == pause, "wrong payload")
    lat, pwd, pgs, rls = timing
    pages = (row["words"]*2 + (4 << pgs)-1) // (4 << pgs)
    check(row["pages"] == pages, "PI page geometry")
    check(job["pi"] == row["entry"] + row["span"] + row["exit"], "PI accounting")
    if arm == "f":
        check(row["entry"]>0 and row["exit"]>0 and 0 <= row["low"] < 31, "FAST unobserved")
    else:
        check(row["entry"] == row["exit"] == 0 and row["low"] == -1, "unexpected arm")
    # Period T=16.0013 ns. Round each generated edge to 1 ps and account
    # for the fixed 16 ns address release. The free-running monitor is 10 ns.
    pc = lambda cycles: round(16001.3*cycles)
    ps = pages*(3*pc(4) + 16000 + pc(lat) + pc(2))
    ps += row["words"]*(pc(pwd+1)+pc(rls+1))
    ps += (row["words"]//64-1)*pc(pause)
    check(abs(ps-row["span"]*10000) <= 10000, "PI duration")


def parse(text, physical, pause):
    check(physical["timing_usable"] and physical["units"]=="Count"
          and physical["extent"]["lba"]==FIRST, "not the native timing capture")
    cfg, = records(text, "FW_SETTINGS", ["rate","gap"])
    meta, = records(text, "FW_OK", "lat reps commands stops violations".split())
    check(cfg == dict(rate=3,gap=10) and meta["lat"] == 10000 and meta["reps"] == 2 and
          not meta["violations"] and "%Error" not in text and "MODEL fifo" not in text,
          "unknown SPI settings or SDRAM error")
    raw, bus = records(text, "FW", FIELDS), records(text, "FW_BUS", BUS)
    check(len(raw) == len(bus) == meta["stops"] and 2*len(raw)==meta["commands"], "job count")
    results = []
    index = 0
    for case in physical["cases"]:
        arm, size = case["arm"], case["n"]
        step = 16 if arm == "d" else 256
        jobs = []
        for offset in range(0,size,step):
            job, pins = raw[index], bus[index]
            check_transfer(job, (case["id"],offset,FIRST+case["off"]+offset,
                                 min(size-offset,step),int(arm!="d"),0))
            check_bus(pins, arm, job, pause)
            jobs.append(dict(sd=job["end"], pi=pins["span"], low=pins["low"],
                             pages=pins["pages"], entry=pins["entry"], leave=pins["exit"],
                             offset=offset, sectors=job["sectors"], extra=job["extra_blocks"]))
            index += 1
        out = dict(case=case["id"], n=size, off=case["off"], arm=arm, jobs=jobs,
                   pin_us=sum(j["pi"] for j in jobs)/TICK_US,
                   sd_us=sum(j["sd"] for j in jobs)/TICK_US,
                   callback_us=case["total"]/COUNT_US)
        if arm != "d":
            out["wait_us"] = case["intervals"]["pi_wait"]/COUNT_US
            out["outside_pins_us"] = out["wait_us"]-out["pin_us"]
        if arm == "f":
            out["read_min"] = case["fast"]["end"] & 31
            out["pin_min"] = jobs[0]["low"]
        results.append(out)
    check(index == len(raw) and len(results) == 90, "unexpected transfer")
    pairs = []
    for triple in physical["triplets"]:
        direct, slow, fast = (results[triple[k+"_id"]] for k in ("direct","staged","fast"))
        delta = slow["pin_us"]-fast["pin_us"]
        observed = slow["wait_us"]-fast["wait_us"]
        pairs.append(dict(n=slow["n"],off=slow["off"],pin_saved_us=delta,
                          wait_saved_us=observed,wait_minus_pin_us=observed-delta,
                          direct_pin_us=direct["pin_us"],direct_sd_us=direct["sd_us"],
                          direct_unexplained_us=direct["callback_us"]-direct["pin_us"]-direct["sd_us"],
                          callback_saved_us=direct["callback_us"]-fast["callback_us"],
                          profile_inclusive_us=slow["callback_us"]-fast["callback_us"]))
    metrics = dict(jobs=index,cases=len(results),commands=meta["commands"],
                   bytes=sum(p["words"]*2 for p in bus),violations=meta["violations"],
                   late=sum(r["late"] for r in raw),min_margin=min(r["sync_margin"] for r in raw),
                   peak_rx=max(r["peak"] for r in raw),extra=sum(r["extra_blocks"] for r in raw))
    metrics.update(summarize(results,pairs))
    return dict(metrics=metrics,pause=pause,cases=results,pairs=pairs)


def summarize(results, pairs):
    metrics = {}
    for arm in "sf":
        rows = [r for r in results if r["arm"]==arm]
        gaps = [r["outside_pins_us"] for r in rows]
        metrics.update({arm+"_min_gap_us":min(gaps),arm+"_max_gap_us":max(gaps),
                        arm+"_mean_abs_us":mean(map(abs,gaps))})
        if arm == "f":
            for key in ("read_min","pin_min"):
                metrics[key+"_lo"] = min(r[key] for r in rows)
                metrics[key+"_hi"] = max(r[key] for r in rows)
            metrics["same_min"] = sum(r["read_min"]==r["pin_min"] for r in rows)
    diffs = [abs(p["wait_minus_pin_us"]) for p in pairs]
    metrics.update(mean_delta_error_us=mean(diffs),max_delta_error_us=max(diffs))
    for n in (1,25,158,204):
        rows = [p for p in pairs if p["n"]==n]
        for k in ("pin_saved_us","wait_saved_us","wait_minus_pin_us"):
            metrics[f"n{n}_{k}"] = mean(p[k] for p in rows)
    return metrics


def study(directory, capture):
    physical = verify_fast([s for s in capture.read_text().splitlines() if s.startswith(FAST_PREFIX)])
    variants, metrics = {}, {}
    for pause in (0,28):
        result = parse(read_log(directory/f"payload{pause}.log","FW_OK,"),physical,pause)
        metrics.update({f"pause{pause}_{k}":v for k,v in result["metrics"].items()})
        variants[pause] = result
    return dict(metrics=metrics,variants=variants,guest=physical["boot"],image=physical["image"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = study(args.directory,args.capture)
    with args.output.open("x") as file:
        json.dump(data,file,indent=2)
        file.write("\n")
    print(json.dumps(data["metrics"]))
