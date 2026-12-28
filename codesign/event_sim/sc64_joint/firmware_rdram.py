"""Two RDRAM landings and two cart pages with ordinary Image C bus exclusion.

Sim's Chain owns the CPU, demand, grant, PI, checkpoint, reset-free lease
and release schedule. Change only the timing of the pending SD completion
when the previous page starts a measured FAST drain.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean

from ..v8_native_buffers import chains, projection_runs
from ..v8_native_rdram import Chain, Policy
from ..v8_sd_profile import HZ, ORDERS, observations
from .firmware_pair import lead, shape, ticks, write_manifest
from .firmware_pair_score import parse
from .ledger import check
from .run import read_log


def load(paths,reference):
    census,physical,tape,routes,scalar=paths
    clocks=observations(json.loads(physical.read_text()))
    parts,control=projection_runs(json.loads(census.read_text()),clocks,tape.read_text(),
                                  routes.read_text(),json.loads(scalar.read_text()))
    retained={r["idx"]:r["retained"] for r in json.loads(reference.read_text())["transitions"]}
    return parts,control,clocks,retained


def lookup(rows):
    table={}
    for v in rows:
        _,w,_,n,*leads=v["args"]
        for k,delay in enumerate(leads):
            row=v["modes"][f"order{k}"]
            table[w,n,delay]=max(0,round(row["delta"]*HZ/1e8))
    return table


def move(width,when):
    if when=="long":
        return width>=157
    if when=="all":
        return True
    check(when=="normal","unknown publication order")
    return False


class Occupancy(Chain):
    """The first legal PI will consume the already confirmed current page."""

    def __init__(self,*args,price,when,missing=None,log=None,**kwargs):
        super().__init__(*args,**kwargs)
        self.price,self.when,self.missing,self.log=price,when,missing,log
        self.last_issue=None
        check(self.depth==2 and self.policy.wire_pct==100,"two pages and full PI only")

    def issue_sd(self):
        prev=self.next_sd
        ready=self.next_pi in self.ready and len(self.rdram)<2
        super().issue_sd()
        if prev!=self.next_sd:
            self.last_issue=self.now
            self.can_move=ready

    def issue_pi(self):
        before=self.now
        ongoing=self.pi is not None
        super().issue_pi()
        if ongoing or self.pi is None or self.sd is None:
            return
        i,wire_end,_=self.pi
        j,end,reserve=self.sd
        check(j==i+1 and self.last_issue is not None,"invalid live pair")
        a,b=self.calls[i],self.calls[j]
        age=before-self.last_issue
        setup=lead(self.charges,a.sectors,self.order)
        check(age>=0 and self.now-before==setup,"different PI prep")
        self.stats["pairs"]+=1
        if self.price is None:
            return
        check(not self.policy.sd_blocked,"double debit")
        # If these operations touch, SD for j would have been submitted
        # immediately before cache publication for i. Swap just those
        # operations, keeping the PI launch fixed. Previous data are
        # confirmed, a destination is free, and the CPU owns the cart.
        shift=0
        if age==0 and self.can_move and move(a.sectors,self.when):
            shift=self.charges[a.sectors][self.order]["charges"]["fast"]["publish_cache"]
            self.stats["reordered"]+=1
            self.stats["issue_delay"]+=shift
            end+=shift
        delay=age+setup-shift
        w,n=shape(a,b)
        key=w,n,ticks(delay)
        remaining=end-self.now
        penalty=0
        if remaining>0:
            self.stats["in_flight"]+=1
            if key in self.price:
                penalty=self.price[key]
            elif self.missing is not None:
                # Only for generating additional pin vectors, never for a score.
                self.missing.setdefault((w,n,age,bool(shift)),(a,b))
                penalty=self.policy_placeholder*(wire_end-self.now)
            else:
                raise ValueError(f"unpriced PI start {key}, age {age}, shift {shift}")
        self.sd=j,end+penalty,reserve
        self.stats["extra_sd"]+=penalty
        self.stats["delayed"]+=int(penalty>0)
        if self.log is not None:
            self.log.append((a.index,b.index,w,n,age,delay,remaining,shift,penalty,wire_end-self.now))


def collect(data,price):
    parts,_,clocks,retained=data
    missing={}
    for speed in (1,4):
        for when in ("normal","long","all"):
            for upper in (0,1):
                for phase in parts:
                    for g in chains(parts[phase],"chain"):
                        for order in range(len(ORDERS)):
                            c=Occupancy(g,clocks,retained,2,order,Policy(cpu_speed=speed),
                                        price=price,when=when,missing=missing)
                            c.policy_placeholder=upper
                            c.run()
    samples=[]
    for (w,n,age,early),(a,b) in sorted(missing.items()):
        offsets=[]
        for r in range(2):
            cache=clocks[w][r]["charges"]["fast"]["publish_cache"] if early else 0
            offsets.append(ticks(age+lead(clocks,w,r)-cache))
        samples.append(dict(old_idx=a.index,new_idx=b.index,count=0,age=age,
                            early=early,args=[a.sector,w,b.sector,n,*offsets]))
    return samples


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs",nargs=5,type=Path)
    for key in ("reference","pairs","build"):
        p.add_argument(key,type=Path)
    args=p.parse_args()
    data=load(args.inputs,args.reference)
    pins=json.loads(args.pairs.read_text())
    samples=collect(data,lookup(pins["shapes"]))
    print(len(samples),Counter((v["age"],v["early"]) for v in samples))
    write_manifest(samples,args.build)
