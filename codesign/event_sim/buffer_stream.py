"""Reader-neutral ordered FIFO input for Tick's SD, PI and CPU planner."""
from .buffer_planning import Budget, slots
from .v8_native_buffers import Call
from .v8_native_search import (PAGE_B, SECTOR, Policy, Reader, profiles,
                               evaluate)


def _ticks(value):
    if type(value) is not int or value < 0:
        raise ValueError("all Count costs and sector indexes must be nonnegative integers")
    return value


def compile_stream(data):
    """Use reader-provided intervals and charges. No model or measured price defaults."""
    if data["schema"] != "tick-stream-v1":
        raise ValueError("unknown transfer schema")
    jobs = []
    clocks, retained, steps = {}, {}, {}
    samples = len(data["jobs"][0]["prices"]) if data["jobs"] else 0
    if samples not in (1,2):
        raise ValueError("need an ordered stream and one or two samples")
    tail = _ticks(data["sd_tail"])
    size = 0
    for i, row in enumerate(data["jobs"]):
        edge = row["edge"]
        n = _ticks(row["sectors"])
        keep = _ticks(row.get("retained",0))
        if not 0 < n <= PAGE_B//SECTOR or (not i and edge is not None):
            raise ValueError("invalid transfer length or initial edge")
        sector = _ticks(row["sector"])
        if keep and (keep != SECTOR or edge != "within" or not jobs or
                     jobs[-1].sector+jobs[-1].sectors != sector):
            raise ValueError("invalid retained sector")
        retained[i] = keep
        size = max(size,n*SECTOR+keep)
        work = _ticks(row["cpu"])
        offsets = tuple(_ticks(v) for v in row["checkpoints"])
        if any(v >= work or v <= p for v,p in zip(offsets, (0,)+offsets)):
            raise ValueError("progress must increase strictly inside CPU work")
        steps[i] = offsets+(work,) if offsets else 0
        costs, reps = [], []
        if len(row["prices"]) != samples:
            raise ValueError("missing charge sample")
        for sample in row["prices"]:
            submit,sd,setup,wire,restore = (_ticks(c) for c in sample)
            if sd < tail:
                raise ValueError("SD wait must include the charged join")
            costs.append((submit,sd,setup+wire+restore,wire))
            reps.append(dict(charges=dict(fast=dict(publish_cache=0,fast_arm=0,pi_issue=setup,
                                                    pi_wait=wire,fast_restore=restore,tag_release=0))))
        clocks[i,n] = reps
        jobs.append(Call(i,sector,n,len(offsets)+1,2*work,edge,tuple(costs)))
    if type(data["sd_blocked"]) is not bool:
        raise ValueError("declare whether PI blocks SD")
    policy = Policy(check=_ticks(data["check"]), reserve=tail, retained=_ticks(data["copy"]),
                    sd_blocked=data["sd_blocked"])
    # A staging page is the controller's command granule. A reader can
    # provide more than one, and reservations can cut a hole in any page.
    def pool(key, width, align):
        return tuple(slots(data[key],data.get(key+"_occupied",()),width,align))
    budget = Budget(pool("cart",PAGE_B,PAGE_B),pool("ram",size,16),PAGE_B,size,
                    "caller-supplied ranges, conditional")
    reader = Reader({"stream":jobs},clocks,retained,steps,(0,)*samples,0,0,{})
    return dict(profiles(reader,budget,policy=policy))


def main(argv=None):
    import argparse
    import json
    import sys
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stream",type=argparse.FileType("r"),nargs="?",default=sys.stdin)
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--deep",action="store_true")
    args = parser.parse_args(argv)
    try:
        problems = compile_stream(json.load(args.stream))
        score = evaluate(problems,args.workers,args.deep)
    except (KeyError,TypeError,ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(score,allow_nan=False))


if __name__ == "__main__":
    main()
