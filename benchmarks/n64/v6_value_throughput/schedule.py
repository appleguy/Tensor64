"""Generate spill-free Stripe32 dot blocks and bracket in-order core costs."""
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import argparse
import importlib.util
import json
import re

@dataclass(frozen=True)
class Op:
    kind: str
    dst: str = ""
    args: tuple = ()

    @property
    def reads(self):
        return tuple(a for a in self.args if isinstance(a, str))

    def asm(self):
        k, d, a = self.kind, self.dst, self.args
        if k in ("lbu", "lwc1"):
            return f"{k} {d},{a[1]}({a[0]})"
        return k + (" " + ",".join((d, *map(str, a))) if d else "")


def source_ops(pair, slots):
    for k in range(32):
        lane = k % slots
        ia, ib = f"$t{lane*2}", f"$t{lane*2+1}"
        x, y, p, q = (f"$f{8+lane*4+i}" for i in range(4))
        yield Op("lwc1", x, ("$a1", 4*k))
        if pair:
            yield Op("lwc1", y, ("$a2", 4*k))
        for idx, val, off in ((ia, p, 2),) if pair else ((ia, p, 2), (ib, q, 36)):
            yield Op("lbu", idx, ("$a0", k+off))
            yield Op("sll", idx, (idx, 2))
            yield Op("addu", idx, ("$a3", idx))
            yield Op("lwc1", val, (idx, 0))
        # For prompt pairs the second multiply reads the same decoded weight.
        if pair:
            yield Op("mul.s", q, (y, p))
        yield Op("mul.s", p, (x, p))
        if not pair:
            yield Op("mul.s", q, (x, q))
        a, b = f"$f{k%4}", f"$f{4+k%4}"
        yield Op("add.s", a, (a, p))
        yield Op("add.s", b, (b, q))


def wide_ops(prompts, slots):
    rows = 4 // prompts
    width = prompts + rows + (4 if prompts == 2 else 0)
    for k in range(32):
        bank = k % slots
        base = 16 + bank*width
        x = [f"$f{base+i}" for i in range(prompts)]
        q = [f"$f{base+prompts+i}" for i in range(rows)]
        for i, r in enumerate(x):
            yield Op("lwc1", r, ("$a1" if i == 0 else "$a2", 4*k))
        for row in range(rows):
            idx = f"$t{bank*rows+row}"
            yield Op("lbu", idx, ("$a0", k+2+34*row))
            yield Op("sll", idx, (idx, 2))
            yield Op("addu", idx, ("$a3", idx))
            yield Op("lwc1", q[row], (idx, 0))
        for prompt in range(prompts):
            for row in range(rows):
                o = prompt*rows + row
                product = f"$f{base+prompts+rows+o}" if prompts == 2 else q[row]
                yield Op("mul.s", product, (x[prompt], q[row]))
                a = f"$f{4*o+k%4}"
                yield Op("add.s", a, (a, product))


def time_ops(ops, mul_gap, add_gap):
    """In-order issue with data dependencies and a shared FP issue resource."""
    ready, t, fp = {}, 0, 0
    for op in ops:
        t = max(t, *(ready.get(r, 0) for r in op.reads), 0)
        if op.kind in ("mul.s", "add.s"):
            t = max(t, fp)
            fp = t + (mul_gap if op.kind == "mul.s" else add_gap)
        ready[op.dst] = t + {"mul.s": 6, "add.s": 4, "lwc1": 2, "lbu": 2}.get(op.kind, 1)
        t += 1
    return max(t, *(ready.get(f"$f{i}", 0) for i in range(16)))


def schedule(ops, mul_gap, add_gap, ranking):
    reads, last, pred = {}, {}, []
    for i, op in enumerate(ops):
        deps = {last[r]: r for r in op.reads if r in last}
        if op.dst in last:
            deps.setdefault(last[op.dst], None)
        for r in reads.pop(op.dst, ()):
            deps.setdefault(r, None)
        pred.append(deps)
        last[op.dst] = i
        for r in op.reads:
            if r != op.dst:
                reads.setdefault(r, []).append(i)
    height = [1] * len(ops)
    for j in reversed(range(len(ops))):
        for i in pred[j]:
            height[i] = max(height[i], height[j] + 1)
    issued, result, pending = {}, [], list(range(len(ops)))
    fp = t = 0
    last_mul = -3
    latency = {"mul.s": 6, "add.s": 4, "lwc1": 2, "lbu": 2}
    while pending:
        legal = []
        for i in pending:
            op = ops[i]
            if op.kind in ("add.s", "mul.s") and t < fp:
                continue
            if op.kind == "mul.s" and len(result) - last_mul < 3:
                continue
            if all(j in issued and t >= issued[j] +
                   (latency.get(ops[j].kind, 1) if r else 1) for j, r in pred[i].items()):
                legal.append(i)
        if not legal:
            # Permit the hardware interlock, but never adjacent multiply words.
            t += 1
            if any(ops[i].kind == "mul.s" and all(j in issued for j in pred[i]) for i in pending
                   ) and len(result) - last_mul < 3:
                result.append(Op("nop"))
            continue
        if ranking == "critical":
            i = max(legal, key=lambda j: (height[j], -j))
        else:
            i = min(legal, key=lambda j: (ops[j].kind not in ("add.s", "mul.s"), j))
        op = ops[i]
        if op.kind == "mul.s":
            last_mul = len(result)
        if op.kind in ("add.s", "mul.s"):
            fp = t + (mul_gap if op.kind == "mul.s" else add_gap)
        pending.remove(i)
        issued[i] = t
        result.append(op)
        t += 1
    return result


def accepted(repo, pair):
    donor = "v6_value_exact_pair" if pair else "v6_value_exact32"
    file = repo / "benchmarks/n64" / donor / "emit.py"
    # The emitted baseline is compared with the original pinned linked listings.
    spec = importlib.util.spec_from_file_location(donor, file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    src = mod.pair_schedule() if pair else mod.block_schedule()
    reg = {f"{ab}{i}": f"$f{j*4+i}" for j, ab in enumerate("ab") for i in range(4)}
    reg.update(x="$f8", x0="$f8", x1="$f9", weight="$f10", p="$f11", q="$f12",
               w="$a0", **{"in":"$a1"}, in0="$a1", in1="$a2", lut="$a3",
               i="$t0", j="$t1", index="$t0")
    ops = []
    for line in src.splitlines():
        op = re.sub(r"%\[(\w+)\]", lambda m: reg[m[1]], line.strip()[1:-5])
        k, _, operands = op.partition(" ")
        if not operands:
            ops.append(Op(k))
        elif k in ("lbu", "lwc1"):
            d, off, base = re.fullmatch(r"([^,]+),([0-9]+)\(([^)]+)\)", operands).groups()
            ops.append(Op(k, d, (base, int(off))))
        else:
            d, *rest = operands.split(",")
            ops.append(Op(k, d, tuple(int(x) if x.isdigit() else x for x in rest)))
    return ops


MODELS = ((1,1), (3,1), (4,2), (5,3))


def metrics(ops):
    return {"words":len(ops), "opcodes":dict(Counter(op.kind for op in ops)),
            "core_cycles": {f"m{m}a{a}":time_ops(ops,m,a) for m,a in MODELS}}


def find(repo, pair):
    control = accepted(repo, pair)
    trials = {}
    for slots in (2,3,4):
        ops = list(source_ops(pair, slots))
        for m,a in MODELS:
            for r in ("critical","first"):
                key = (slots,m,a,r)
                trials[key] = schedule(ops,m,a,r)
    def rank(key):
        differences = [time_ops(trials[key],m,a) - time_ops(control,m,a) for m,a in MODELS]
        return max(differences), sum(differences)
    best = min(trials, key=rank)
    return control, trials[best], best, trials


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo", type=Path)
    ap.add_argument("--assembly", action="store_true")
    args = ap.parse_args()
    result = {}
    if args.assembly:
        print(".set noreorder\n.text")
    for pair in (False, True):
        control, candidate, best, trials = find(args.repo, pair)
        key = "pair" if pair else "one"
        result[key] = dict(control=metrics(control), candidate=metrics(candidate), trial=best,
                           variants={str(k): metrics(v) for k,v in trials.items()})
        if args.assembly:
            for suffix, ops in (("control", control), ("candidate", candidate)):
                f = key + "_" + suffix
                print(f".p2align 5\n.globl {f}\n{f}:")
                print("\n".join(op.asm() for op in ops))
                print(f".globl {f}_end\n{f}_end:\njr $ra\nnop")
    for prompts in (1, 2):
        key = "wide_one" if prompts == 1 else "wide_pair"
        single = accepted(args.repo, prompts == 2)
        options = {(m,a,r): schedule(list(wide_ops(prompts, 2)),m,a,r)
                   for m,a in MODELS for r in ("critical", "first")}
        best = min(options, key=lambda x: sum(time_ops(options[x],m,a) for m,a in MODELS))
        ops = options[best]
        result[key] = dict(control_per_block=metrics(single), candidate=metrics(ops), trial=best,
                           variants={str(k): metrics(v) for k,v in options.items()})
        if args.assembly:
            print(f".p2align 5\n.globl {key}\n{key}:")
            print("\n".join(op.asm() for op in ops))
            print(f".globl {key}_end\n{key}_end:\njr $ra\nnop")
    if not args.assembly:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
