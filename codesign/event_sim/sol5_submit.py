"""Paired useful work in the SOL5 W4 submit/complete gap, in CP0 Count.

Keep all matched repetitions and both AB and BA directions. A host join is
an observation cost. Its reduction alone does not price work hidden.
"""
import argparse
import json
from pathlib import Path
import sys

from .sc64_joint_service import MHZ, summary


def terms(data):
    frame = data["elapsed"]
    result = dict(wall=frame["total"], join=frame["join"], cpu=frame["cpu"],
                  setup=frame["setup"], submit=frame["submit"]+frame["flush"],
                  gap=frame["before"]+frame["between"], unpack=frame["unpack"],
                  scale=frame["scale"], drain=frame["drain"])
    if 2*result["wall"] != sum(result.values()):
        raise ValueError("stages do not partition sample")
    return result


def pair(serial, overlap):
    a,b = map(terms, (serial,overlap))
    if serial["rep"] != overlap["rep"]:
        raise ValueError("unpaired repetition")
    saved = {k:a[k]-b[k] for k in a}
    return dict(rep=serial["rep"],serial=a,overlap=b,saved=saved,
                cpu_tax=-saved["cpu"], join_reduction=saved["join"],
                other_tax=saved["join"]+saved["cpu"]-saved["wall"],
                net=saved["wall"])


def compare(pairs):
    """A rep is paired with the same rep of the immediately neighboring arm."""
    stats = {k:summary([p[k] for p in pairs]) for k in
             ("net","cpu_tax","join_reduction","other_tax")}
    for arm in ("serial","overlap","saved"):
        stats[arm] = {k:summary([p[arm][k] for p in pairs]) for k in pairs[0][arm]}
    stats.update(wins=sum(p["net"]>0 for p in pairs),
                 losses=sum(p["net"]<0 for p in pairs),
                 total_reps=len(pairs))
    return stats


def score(record):
    """Require a physical receipt. Offline logs run only the functional decoder."""
    if (record.get("status") != "complete" or record.get("evidence") != "physical-capture"
            or record.get("target") != "sol5-submit" or record.get("state") != "sol5-submit"
            or not record.get("readback_verified") or not record.get("sram_before")
            or record["sram_before"] != record.get("sram_after")
            or not record["result"].get("timing_usable")):
        raise ValueError("need successful verified SOL5 physical capture")
    cases = record["result"]["cases"]
    if len(cases) != 16:
        raise ValueError("need all sixteen cases")
    detail = {}
    metrics = dict(cases=len(cases),samples=0,dots=0,scores=0)
    for i,(rows,live) in enumerate(((32,16),(32,32),(224,16),(224,32))):
        name = f"r{rows}_k{live}"
        group = cases[i*4:i*4+4]
        for j, (arm,expected) in enumerate(zip(group, ("serial","overlap","overlap","serial"))):
            if ((arm["id"],arm["arm"],arm["rows"],arm["live"]) != (4*i+j,expected,rows,live)
                    or len(arm["samples"]) != 8 or not arm["check"]["ok"]):
                raise ValueError(f"wrong matched arm {4*i+j}")
            metrics["samples"] += len(arm["samples"])
            for field in ("dots","scores"):
                metrics[field] += arm["check"][field]
        comparisons = []
        for j,k in ((0,1),(3,2)):
            for left,right in zip(group[j]["samples"],group[k]["samples"],strict=True):
                comparisons.append(dict(serial_id=group[j]["id"], overlap_id=group[k]["id"],
                                        **pair(left,right)))
        by = compare(comparisons)
        detail[name] = dict(rows=rows,live=live,all=by,
                            ab=compare(comparisons[:8]),ba=compare(comparisons[8:]),
                            first=compare([p for p in comparisons if p["rep"]==0]),
                            warm=compare([p for p in comparisons if p["rep"]>0]), pairs=comparisons)
        values = dict(saved_us=by["net"]["mean"]/MHZ, wins=by["wins"], losses=by["losses"],
                      mean_fraction_saved=by["net"]["total"]/by["serial"]["wall"]["total"],
                      first=detail[name]["first"]["net"]["mean"],
                      warm=detail[name]["warm"]["net"]["mean"],
                      ab=detail[name]["ab"]["net"]["mean"],ba=detail[name]["ba"]["net"]["mean"])
        for field in ("net","join_reduction","cpu_tax","other_tax"):
            for s in ("min","median","mean","max"):
                values[field+"_"+s] = by[field][s]
        for arm in ("serial","overlap"):
            values.update({f"{arm}_{k}":v["mean"] for k,v in by[arm].items()})
        metrics.update({name+"_"+k:v for k,v in values.items()})
    return dict(evidence="MEASURED-PHYS", units="Count unless stated", mhz=MHZ,
                build=record["result"]["boot"], cases=detail,
                limits="Synthetic resident INT4 and previous-row FP16 QK. No PI stream, "
                       "no whole prompt, no recurrence. Join includes host observation."),metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    directory = parser.parse_args().directory
    result,metrics = score(json.load(sys.stdin))
    for name,data in (("score.json",result),("tracking-metrics.json",metrics)):
        (directory/name).write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in metrics.items() if k.endswith(("saved_us","wins","losses"))}))


if __name__ == "__main__":
    main()

# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.54
