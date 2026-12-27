"""Optimistic per-item service envelope for independent streams and serial work.

The streams can run concurrently, so their times compete, never add. A service
rate supplied from a different workload is a sensitivity, not a measured limit.
All bytes are payload bytes and rates are decimal MB/s.
"""
from argparse import ArgumentParser
from dataclasses import dataclass, asdict
from math import isfinite
from pathlib import Path
import json

from . import v6_rate_frontier as rates


@dataclass(frozen=True)
class Budget:
    compute_ms: float
    setup_ms: float
    pi_bytes: float
    sd_bytes: float
    pi_mb_s: float
    sd_mb_s: float

    def price(self, target_ms, *, speed=1.0, pi_kept=1.0, sd_kept=1.0):
        if not (0 <= sd_kept <= 1 and isfinite(self.sd_bytes) and self.sd_bytes >= 0
                and isfinite(self.sd_mb_s) and self.sd_mb_s > 0):
            raise ValueError("invalid outbound bytes or media service")
        base = rates.frontier(self.compute_ms, self.setup_ms, self.pi_bytes, self.pi_mb_s,
                              target_ms, compute_speed=speed, bytes_kept=pi_kept)
        lanes = dict(compute=base["compute_path_ms"], pi=base["pi_service_ms"],
                     sd=self.sd_bytes*sd_kept/(1000*self.sd_mb_s))
        wall = max(lanes.values())
        def trim(n, rate):
            return max(0., 1-1000*rate*target_ms/n) if n else 0.
        return dict(lanes_ms=lanes, ideal_ms=wall, longest=[k for k,v in lanes.items() if v==wall],
                    required_speed=base["required_compute_speed"],
                    pi_removed=trim(self.pi_bytes,self.pi_mb_s),
                    sd_removed=trim(self.sd_bytes,self.sd_mb_s),
                    required_sd_mb_s=self.sd_bytes*sd_kept/(1000*target_ms),
                    required_pi_mb_s=base["required_pi_mb_s"],
                    excess_ms=max(0.,wall-target_ms))


def load_v6(root):
    def read(name):
        return json.loads((root/name).read_bytes())
    measured = read("pi-sd-mixed-measured/comparison.json")
    if not measured["timing_usable"] or not measured["trace_usable"]:
        raise ValueError("missing mixed transport evidence")
    n = sum(x["sectors"] for x in measured["windows"])*512
    raw = measured["summary"]["overlap"]
    # The recorded bracket ends at the later of the last DMA and DAT edges. Its
    # midpoint avoids substituting a late software observation for service.
    span = (raw["raw_end_lo"]+raw["raw_end_hi"])/2
    media = n/(1000*rates.ms(span))
    names = ("resident-history-integration/replay.json","resident-history-target-gap/score.json",
             "pi-full-resident-measured/comparison.json","chain-all-hot-measured/comparison.json",
             "chain-resident-measured/comparison.json","console-cycle-20261227/search/depth/search.json")
    report = rates.calculate(*(read(name) for name in names))
    out = dict(pi_mb_s=report["pi_mb_s"],sd_mb_s=media,reference_bytes=n,raw_count=span,
               raw_count_range=[raw["raw_end_lo"],raw["raw_end_hi"]],
               tokens=report["tokens"],head_ms=report["head"]["wall_ms"],
               expert_consumer_ms=report["expert"]["consumer_ms"],plans={})
    metrics = dict(reference_bytes=n,sd_mb_s=media)
    for name, row in report["depth"].items():
        plan = out["plans"][name] = dict(
            simulated_ms=row["depth_four_ms"],sd_jobs=row["sd_jobs"])
        # The two histories are c128. Do not carry these SD bytes to c384.
        ctx = report["contexts"]["128"]
        plan["inputs"] = asdict(b := Budget(ctx["scalable_compute_proxy_ms"],
            ctx["remaining_serial_proxy_ms"],ctx["pi_bytes"],row["sd_bytes_per_token"],
            report["pi_mb_s"],media))
        plan["targets"] = {}
        for t in rates.TARGETS:
            v = b.price(t)
            plan["targets"][str(t)] = v
            metrics.update({f"{name}_{t}_{k}":v[k] for k in
                            ("ideal_ms","required_speed","sd_removed","pi_removed","required_sd_mb_s","required_pi_mb_s")})
        plan["examples"] = {}
        for label,kw in (("unchanged",{}),("compute",{"speed":2.5}),
                         ("pi",{"speed":2.5,"pi_kept":.55}),
                         ("all",{"speed":2.5,"pi_kept":.55,"sd_kept":.40})):
            v = b.price(1200,**kw)
            plan["examples"][label] = dict(controls=kw,**v)
            metrics[f"{name}_{label}_ms"] = v["ideal_ms"]
    out["scope"] = ("c128 depth-four replay. Hypothetical perfect overlap on unchanged service prices. "
                    "No claim of simultaneous rates, a deployed model or a valid change to model quality.")
    return out,metrics


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--metrics",type=Path)
    a = p.parse_args()
    report,metrics = load_v6(a.root)
    if a.metrics:
        a.metrics.write_text(json.dumps(metrics,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__ == "__main__":
    main()

# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.11.18
