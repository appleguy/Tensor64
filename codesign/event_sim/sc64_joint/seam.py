"""Replay stable213 slots 125/126 with live PI, failed SD commands and suffix recovery."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import shlex
import subprocess

from .replay_score import records
from .run import read_log
from .traffic import prefix

# Hint, idle clocks per block, total return ps, data-dependent skew (0=none, 1=all, 2=from job 2),
# mode on retry (2=25 MHz or 3=50 MHz), delay after missed polls (core ticks).
CASES = {
    "off": (0, 0, 8000, 0, 2, 1000),
    "on": (4, 0, 8000, 0, 2, 1000),
    "off4": (0, 4, 8000, 0, 2, 1000),
    "on4": (4, 4, 8000, 0, 2, 1000),
    "early": (4, 0, 19999, 0, 2, 1000),
    "late_off": (0, 0, 20338, 0, 2, 1000),
    "late4": (4, 4, 20338, 0, 2, 1000),
    "late_fast": (4, 0, 20338, 0, 3, 1000),
    "late": (4, 0, 20338, 0, 2, 1000),
    "skew_off": (0, 0, 19338, 2, 2, 1000),
    "skew_fast": (4, 0, 19338, 2, 3, 1000),
    "skew": (4, 0, 19338, 2, 2, 1000),
    "skew_first": (4, 0, 19338, 1, 2, 1000),
    "off_poll": (0, 0, 8000, 0, 2, 0),
    "on_poll": (4, 0, 8000, 0, 2, 0),
    "late_poll": (4, 0, 20338, 0, 2, 0),
    "skew_poll": (4, 0, 19338, 2, 2, 0),
}
CONFIG = "hint gap ps skew retry pause".split()
TRY = ("attempt mode kept tail idle status retired fault ack polls visits pi_writes bad_dq "
       "blocked full stopped commands stops joins").split()
PI = "attempt piece cart size seen wait start first end floor polls before_ack ack".split()
SD = "attempt job lba cart first rx dma commit head poll visible".split()


def plan_for(name):
    return replace(prefix("stable213", 125, 127, fill=True), pause=CASES[name][-1]).check()


def run(build, name):
    hint, gap, ps, skew, retry, _ = CASES[name]
    manifest = build / f"seam_{name}.plan"
    data = plan_for(name).manifest()
    if not manifest.exists():
        with manifest.open("x") as f:
            f.write(data)
    if manifest.read_text() != data:
        raise ValueError("stale plan")
    log = f"seam_{name}.log"
    flags = ["./Vtb_chip", "+DIGEST=/dev/null", "+LIMIT=125000000", "+RP="+manifest.name,
             "+SEAM", f"+FOLLOW={hint}", f"+SGAP={gap}", f"+DATPS={ps}", f"+SPLIT={skew}",
             f"+RETRY={retry}"]
    cmd = (f"ulimit -c 0; set -C; if test ! -f {log}; then {shlex.join(flags)} > {log} 2>&1 "
           f"|| exit 1; fi; awk '/^SEAM_OK$/ {{n++}} END {{exit !(n==1)}}' {log}")
    result = subprocess.run(["fleet-ssh", "-C", str(build), "mac.local", cmd], check=False)
    print(name, "finished" if result.returncode == 0 else "check log", flush=True)
    return result.returncode == 0


def validate_piece(spec, row, i, attempt, released, previous_ack, earliest):
    if (row["piece"] != i or row["attempt"] != attempt["attempt"]
            or (row["cart"], row["size"]) != (spec.cart, spec.size)
            or not spec.need <= row["seen"] <= attempt["retired"]
            or not earliest <= row["wait"] <= row["start"] < row["first"] < row["end"] <= attempt["idle"]
            or row["start"] < released or row["floor"] < 1
            or row["before_ack"] != previous_ack or row["ack"] != previous_ack+spec.size):
        raise ValueError(("invalid joined piece", row))
    return row["ack"]


def decode(name, text, sample_ns=30):
    if (text.splitlines().count("SEAM_OK") != 1 or "%Error" in text or "FAIL" in text
            or "MODEL fifo overflow" in text):
        raise ValueError("incomplete seam trial: "+name)
    plan = plan_for(name)
    cfg, = records(text, "SEAMCFG", CONFIG)
    if tuple(cfg.values()) != CASES[name]:
        raise ValueError("wrong schedule")
    attempts = records(text, "SEAMTRY", TRY)
    reads = records(text, "SEAMPI", PI)
    writes = records(text, "SEAMSD", SD)
    switches = records(text, "SEAMCLOCK", ["off", "verified", "mode"])
    phases = records(text, "PHASE", "sample mode period age".split())
    end, = records(text, "SEAMEND", "retired pieces ack words wrong bad transitions".split())
    if not 1 <= len(attempts) <= 2 or len(switches) != len(attempts)-1 or len(phases) != len(attempts):
        raise ValueError("missing primary or retry")
    retired = ack = used = emitted = 0
    released = {}
    for index, (a, phase) in enumerate(zip(attempts, phases, strict=True)):
        status = a["status"] & 0xffffffff
        mode = cfg["retry"] if index else 3
        failure = a["retired"] != 2
        if (a["attempt"] != index or a["mode"] != mode or a["kept"] != retired
                or not retired <= a["retired"] <= 2 or not status >> 31 or status & (1<<15)
                or (status >> 16 & 63) != a["retired"]-retired or status & 63 != 2-retired
                or bool(status & (1<<30)) != failure or (a["fault"] >= 0) != failure
                or (failure and not a["tail"] < a["fault"] <= a["idle"])
                or (not failure and a["bad_dq"]) or a["commands"] != 2*a["stops"]
                or a["visits"] != 3552*(a["stops"]+a["joins"])
                or a["stops"]+a["joins"] != a["retired"]-retired+int(failure)
                or (a["joins"] and (index or not cfg["hint"]))
                or phase != dict(sample=index, mode=mode, period=40 if mode==2 else 20,
                                 age=sample_ns if mode==2 else 20)):
            raise ValueError(("bad attempt", name, a, phase))
        a["status"] = f"{status:08x}"
        if index:
            change, = switches
            if not (retired < 2 and attempts[0]["idle"] < change["off"] < change["verified"]
                    < a["tail"] and change["mode"] == mode):
                raise ValueError("bad rearm sequence")
        elif a["tail"]:
            raise ValueError("wrong origin")
        for job in range(retired, 2):
            w = writes[used]
            used += 1
            spec = plan.writes[job]
            if (w["attempt"], w["job"], w["lba"], w["cart"]) != (index, job, spec.lba, spec.cart):
                raise ValueError("wrong suffix address")
            if job < a["retired"]:
                if not (a["tail"] <= w["first"] <= w["rx"] <= w["dma"] <= w["commit"]
                        <= w["head"] <= w["visible"] <= a["idle"] and w["poll"] < w["visible"]):
                    raise ValueError(("premature retirement", w))
                released[job+1] = w["visible"]
            elif (w["head"], w["poll"], w["visible"]) != (-1, -1, -1):
                raise ValueError("unretired observer")
        earliest = a["tail"]
        while emitted < len(reads) and reads[emitted]["attempt"] == index:
            r = reads[emitted]
            spec = plan.reads[emitted]
            ack = validate_piece(spec, r, emitted, a, released[spec.need], ack, earliest)
            earliest = r["end"]
            emitted += 1
        retired = a["retired"]
        if ack != a["ack"] or ack != retired*56832 or (failure and earliest > a["fault"]):
            raise ValueError("invalid release")
    if (used != len(writes) or emitted != len(reads) or end["wrong"] or end["bad"]
            or ack != end["words"]*2 or ack != end["ack"] or retired != end["retired"]
            or emitted != end["pieces"] or (len(attempts)==1 and retired<2)
            or bool(end["transitions"]) != (cfg["ps"] > 8000)
            or (attempts[0]["retired"] > 0 and attempts[0]["pi_writes"] == 0)):
        raise ValueError("bad consumer total")
    return dict(config=cfg, attempts=attempts, pi=reads, sd=writes,
                switches=switches, phases=phases, end=end)


def reduce_cases(build, reference=None, sample_ns=30):
    cases = {name: decode(name, read_log(build/f"seam_{name}.log", "SEAM_OK"), sample_ns)
             for name in CASES}
    measurements = dict(cases=len(cases), retried=0, faults=0, recovered=0,
                        words=0, bad=0, short_reads=0)
    for name, data in cases.items():
        end, tries, reads = data["end"], data["attempts"], data["pi"]
        measurements["retried"] += len(tries)-1
        measurements["faults"] += end["retired"] != 2
        measurements["recovered"] += len(tries)==2 and end["retired"]==2
        measurements["words"] += end["words"]
        measurements["bad"] += end["wrong"]+end["bad"]
        measurements["short_reads"] += sum(r["size"]==256 for r in reads)
        measurements[name+"_first_ack"] = reads[2]["end"] if len(reads) >= 3 else -1
        measurements[name+"_final_ack"] = reads[4]["end"] if len(reads)==5 else -1
        measurements[name+"_primary_ack_bytes"] = tries[0]["ack"]
        measurements[name+"_primary_dq_errors"] = tries[0]["bad_dq"]
        measurements[name+"_primary_pi_writes"] = tries[0]["pi_writes"]
        if len(tries)==2:
            measurements[name+"_fault_to_tail"] = tries[1]["tail"]-tries[0]["fault"]
    if reference is not None:
        source = json.loads(reference.read_text())["cases"]
        if cases.keys() != source.keys():
            raise ValueError("different comparison cases")
        changed = [name for name in cases if cases[name] != source[name]]
        measurements["different_cases"] = len(changed)
        return dict(metrics=measurements, comparison=reference.parent.name,
                    cases={name: cases[name] for name in changed})
    return dict(metrics=measurements, cases=cases)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("build", type=Path)
    cli.add_argument("--run", action="store_true")
    cli.add_argument("--only", nargs="+", choices=CASES)
    cli.add_argument("--match", type=Path, help="retain only cases different from this baseline")
    cli.add_argument("--sample-ns", type=int, choices=[20, 30], default=30,
                     help="required observed sampling age at 25 MHz, 20 in the original control")
    args = cli.parse_args()
    if args.run:
        with ThreadPoolExecutor(max_workers=2) as pool:
            ok = list(pool.map(lambda key: run(args.build, key), args.only or list(CASES)))
        raise SystemExit(0 if all(ok) else 1)
    if args.only:
        cli.error("--only is for --run")
    print(json.dumps(reduce_cases(args.build, args.match, args.sample_ns), indent=2))
