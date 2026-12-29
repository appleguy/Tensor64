"""Score one TBSB USB transcript. Operator verifies image, extent and return to idle."""
import argparse
import json
from pathlib import Path
from statistics import mean

HZ = 46875000
READY = "TBSB,READY,aux=53444231"
END = "TBSB,END,runs=8,bad=0,drain=1,release=1"


def score(lines):
    rows = [s.strip() for s in lines if s.startswith("TBSB,")]
    if len(rows) != 19 or rows[0] != READY or rows[-1] != END:
        raise ValueError("incomplete or failed TBSB capture")

    def read(row, kind, fields):
        tag, phase, *values = row.split(",")
        if (tag,phase)!=("TBSB",kind) or [v.partition("=")[0] for v in values]!=fields.split():
            raise ValueError("wrong record or missing field")
        record = {k:int(v,16 if k=="raw" else 10)
                  for k,_,v in (v.partition("=") for v in values)}
        if any(not 0<=v<2**32 for v in record.values()):
            raise ValueError("not an unsigned word")
        return record

    state = read(rows[-2], "STATE", "c1 after flags aux")
    if state["c1"]!=state["after"] or state["flags"]&7!=7 or state["aux"]!=1:
        raise ValueError("config, SD status or AUX changed")
    prev = 0
    trials = []
    for i in range(8):
        r = read(rows[1+2*i],"CASE","i start post a0 a1 head raw end ready hit done")
        d = read(rows[2+2*i],"DATA","i pi warm polls bad sum bytes")
        ring, size, valid, checksum = (3,104448,104448,13498844) if i<4 else (2,74240,73728,9217787)
        early = i%4 in (1,2)
        order = "a0 a1 head" if early else "head a0 a1"
        keys = ("start post "+order+" end ready hit done").split()
        seq = [prev]+[r[k] for k in keys]
        if (any(x>=y for x,y in zip(seq,seq[1:])) or (r["i"],d["i"])!=(i,i)
                or d["bad"] or not d["polls"] or r["raw"]!=(0x80000000|(ring<<16)|ring)
                or d["bytes"]!=valid or d["sum"]!=checksum
                or not 0<d["pi"]<=r["a1"]-r["a0"] or not 0<d["warm"]<=r["done"]-r["hit"]):
            raise ValueError(f"invalid sample {i}")
        prev = r["done"]
        # A blocked the observer in the early order. HEAD is only an upper bound.
        ticks = dict(issue_idle=d["pi"], pi_control=r["a1"]-r["a0"]-d["pi"],
                     post_to_both=r["end"]-r["post"], post_to_head=r["head"]-r["post"],
                     exposed_poll=r["head"]-(r["a1"] if early else r["post"]),
                     launch=r["post"]-r["start"], stop_compare_prepare=r["ready"]-r["end"],
                     warm_issue_idle=d["warm"], warm_total=r["done"]-r["ready"])
        trials.append(dict(i=i, early=early, sd_B=size, hit_B=valid, polls=d["polls"],
                           pi_MBps=size*HZ/d["pi"]/1e6, warm_MBps=valid*HZ/d["warm"]/1e6,
                           us={k:round(t*1e6/HZ,4) for k,t in ticks.items()}))
    result = {}
    for job,group in (("gate",trials[:4]),("router",trials[4:])):
        avg = {name:{k:mean(t["us"][k] for t in group if t["early"]==early)
                     for k in group[0]["us"]} for early,name in enumerate(("serial","shared"))}
        result[job] = dict(avg_us=avg, interference_us=avg["shared"]["issue_idle"]-avg["serial"]["issue_idle"],
                           saved_wall_us=avg["serial"]["post_to_both"]-avg["shared"]["post_to_both"])
    return dict(hz=HZ, samples=trials, effects=result, state=state)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("usb",type=Path)
    print(json.dumps(score(cli.parse_args().usb.read_text().splitlines()),indent=2))
