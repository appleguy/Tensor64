"""Validate one loaded 205-sector image and FAST reads at every refresh phase."""
import argparse
from collections import Counter
import json
from pathlib import Path

from .firmware_pi import BUS, FIRST, check_bus
from .firmware_read import FIELDS, check_transfer
from .ledger import check
from .replay_score import records
from .run import read_log

PHASES = 782
SECTORS = 205
WORDS = 256*SECTORS
PHASE = ("case start shift pause low fill age_ps word at_fill ref pre act prior_pre prior_act "
         "refreshes activates").split()


def check_phase(row, pins, index, pause, shift):
    check((row["case"], row["start"], row["shift"], row["pause"]) ==
          (index+1, index, shift, pause), "wrong phase order")
    check(row["low"] == pins["low"] and 0 <= row["low"] < 31, "wrong FAST minimum")
    check(1 <= row["word"] < WORDS and 2 <= row["fill"] <= row["at_fill"] <= 16
          and row["age_ps"] > 0, "next word unavailable")
    check(row["refreshes"] > 0 and row["activates"] >= row["refreshes"], "missing refresh")
    # Age is measured back from the capture. A more recent command has a
    # smaller age. Keep the actual commands regardless of this classification.
    row["column"] = row["word"] % 1024
    row["refresh_then_reopen"] = int(
        row["prior_pre"] > row["ref"] > row["prior_act"] > row["pre"] > row["act"] >= 0)
    row["recent_refresh"] = int(0 <= row["ref"] <= 40)


def summarize(rows):
    def hist(key):
        return dict(sorted(Counter(r[key] for r in rows).items()))

    populations = {k:hist(k) for k in ("low", "fill", "column", "refreshes", "activates")}
    joint = Counter((r["low"], r["fill"]) for r in rows)
    groups = [dict(low=k[0], fill=k[1], cases=count) for k,count in sorted(joint.items())]
    earliest = min(rows, key=lambda r:r["age_ps"])
    thinnest = min(rows, key=lambda r:(r["low"], r["age_ps"]))
    metrics = dict(launches=len(rows), words=len(rows)*WORDS, lookaheads=len(rows)*(WORDS-1),
                   min_age_ps=earliest["age_ps"], shortest_at=earliest["word"],
                   shortest_phase=earliest["start"],
                   max_min_age_ps=max(r["age_ps"] for r in rows),
                   first_column=sum(r["column"] == 0 for r in rows),
                   recent_refresh=sum(r["recent_refresh"] for r in rows),
                   reopen=sum(r["refresh_then_reopen"] for r in rows),
                   min_fill=min(populations["fill"]), max_fill=max(populations["fill"]),
                   min_status=min(populations["low"]), max_status=max(populations["low"]),
                   status2=populations["low"].get(2,0), violations=0)
    return dict(metrics=metrics, histograms=populations, joint=groups,
                shortest=earliest, thinnest=thinnest, rows=rows)


def parse(text, pause, shift=1000):
    footer, = records(text,"FW_OK","lat reps commands stops violations".split())
    setup, = records(text,"FW_SETTINGS",["rate","gap"])
    settings, = records(text,"FW_PHASE_OK","steps shift pause".split())
    check(footer == dict(lat=10000,reps=1,commands=2,stops=1,violations=0) and
          setup == dict(rate=3,gap=10) and "FAIL" not in text and "%Error" not in text and
          "MODEL fifo" not in text, "unexpected control run")
    check(settings == dict(steps=PHASES,shift=shift,pause=pause), "wrong sweep")
    job, = records(text,"FW",FIELDS)
    check_transfer(job,(0,0,FIRST,SECTORS,1,0))
    boot, *all_pins = records(text,"FW_BUS",BUS)
    check_bus(boot,"s",job,pause)
    rows = records(text,"FW_PHASE",PHASE)
    check(len(rows) == len(all_pins) == PHASES, "incomplete phase set")
    for index, (pins,row) in enumerate(zip(all_pins,rows,strict=True)):
        # The deliberate phase alignment wait is part of entry, outside the
        # payload. Recheck page and edge timing for every accepted halfword.
        elapsed = pins["entry"] + pins["span"] + pins["exit"]
        check_bus(pins,"f",dict(case=index+1,offset=0,seen=WORDS,pi=elapsed),pause)
        check_phase(row,pins,index,pause,shift)
    return dict(load=job,settings=settings,**summarize(rows))


def study(directory):
    variants, metrics = {}, {}
    for pause in (28,0):
        variant = parse(read_log(directory/f"phase{pause}.log","FW_PHASE_OK,"),pause)
        variants[pause] = variant
        metrics.update({f"pause{pause}_{k}":v for k,v in variant["metrics"].items()})
    return dict(variants=variants,metrics=metrics)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory",type=Path)
    cli.add_argument("output",type=Path)
    args = cli.parse_args()
    data = study(args.directory)
    with args.output.open("x") as f:
        json.dump(data,f,indent=2)
        f.write("\n")
    print(json.dumps(data["metrics"]))
