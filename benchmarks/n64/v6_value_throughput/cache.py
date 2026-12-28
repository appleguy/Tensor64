"""Count cache tag replacements for the actual issued access order."""
from collections import Counter
from pathlib import Path
import json
import random
import sys

from schedule import MODELS, find, schedule, time_ops, wide_ops

LUT = 0x5ee940
X0 = 0x5efd00
# Example clean two-row color, not a claim about V6QL prefill installation.
X1 = X0 + 0x1080
SLOTS = (0x641f00, 0x64ff00, 0x27df00, 0x477f00)


def simulate(ops, step, slot, seed):
    rng = random.Random(seed)
    payload = rng.randbytes(52224)
    tags = [-1]*512
    misses, loads = Counter(), Counter()

    def visit(addr, kind):
        line = addr >> 4
        index = line % 512
        loads[kind] += 1
        misses[kind] += tags[index] != line
        tags[index] = line

    for stripe in range(2):
        for group in range(24):
            for row in range(0, 32, step):
                w = slot + (stripe*24*32 + group*32 + row)*34
                regs = {"$a0":w, "$a1":X0+128*group, "$a2":X1+128*group, "$a3":LUT}
                for ins in ops:
                    k, d, a = ins.kind, ins.dst, ins.args
                    if k == "sll":
                        regs[d] = regs[a[0]] << a[1]
                    elif k == "addu":
                        regs[d] = regs[a[0]] + regs[a[1]]
                    elif k == "lbu":
                        addr = regs[a[0]] + a[1]
                        visit(addr,"weight")
                        regs[d] = payload[addr-slot]
                    elif k == "lwc1":
                        addr = regs[a[0]] + a[1]
                        visit(addr, "lut" if LUT <= addr < LUT+1024 else "activation")
                # Companion half scale reads revisit the starts of the records.
                for offset in range(0, 34*step, 34):
                    visit(w+offset, "weight")
    return dict(loads=loads, misses=misses)


def main():
    root = Path(sys.argv[1])
    result = {}
    for pair in (False, True):
        control, candidate, _, _ = find(root, pair)
        shape = "pair" if pair else "one"
        step = 1 if pair else 2
        pool = [schedule(list(wide_ops(2 if pair else 1, 2)),m,a,r)
                for m,a in MODELS for r in ("critical", "first")]
        wide = min(pool, key=lambda ops: sum(time_ops(ops,m,a) for m,a in MODELS))
        result[shape] = [
            dict(slot=slot, seed=seed, control=simulate(control,step,slot,seed),
                 candidate=simulate(candidate,step,slot,seed),
                 wide=simulate(wide,2*step,slot,seed))
            for slot in SLOTS for seed in (3,17,6144)]
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
