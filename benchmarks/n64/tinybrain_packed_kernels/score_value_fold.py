"""Score TBVF and TBVP on the offline build host. Replay the linked V tile in Tick."""
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
from statistics import mean
import subprocess
import sys

import run_value_pair as pair

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from codesign.pipeline.rsp import decode, simulate_rsp

# Check load segments on the build host. Only decoded operations, counters
# and addresses are returned. The raw images and logs stay where built.
AUDIT = r'''
import json, struct
from pathlib import Path

def audit():
    name = next(Path(".").glob("tinybrain_packed_value_*.z64"))
    rom = name.read_bytes()
    elf = Path("obj", name.stem+".elf").read_bytes()
    assert elf[:6] == b"\x7fELF\x01\x02"
    ph = struct.unpack_from(">I", elf, 28)[0]
    stride, count = struct.unpack_from(">HH", elf, 42)
    segments = [struct.unpack_from(">8I",elf,ph+i*stride) for i in range(count)]
    syms = {}
    for row in Path("cpu.nm").read_text().splitlines():
        p = row.split()
        if len(p) in (3,4):
            syms[p[-1]] = int(p[0],16), int(p[1],16) if len(p)==4 else 0

    def at(addr,n):
        for typ,off,start,_,size,*_ in segments:
            if typ==1 and start<=addr and addr+n<=start+size:
                return elf[off+addr-start:off+addr-start+n]
        raise ValueError(hex(addr))

    def check_rsp(symbol,expected):
        start = syms[symbol+"_start"][0]
        end = syms[symbol+"_end"][0]
        data = at(start,end-start)
        assert data==Path(expected).read_bytes() and len(data)==352
        assert start%16==0 and rom.count(data)==1
        ops = []
        for w, in struct.iter_unpack(">I",data):
            op = w>>26
            rs,rt,rd,vd = [(w>>shift)&31 for shift in (21,16,11,6)]
            if op==9:
                text = "addiu t%d,%s,%d"%(rt-8,"t%d"%(rs-8) if rs else "zero",
                                         ((w&65535)^32768)-32768)
            elif op in (50,58):
                kind,unit = {(50,4):("lqv",16),(50,6):("lpv",8),(58,4):("sqv",16)}[op,rd]
                assert not w&0x780
                text = "%s $v%02d,%d(t%d)"%(kind,rt,unit*(((w&127)^64)-64),rs-8)
            elif op==18:
                if w&63==29:
                    assert rs in (24,25)
                    text = "vsar $v%02d,%s"%(vd,"HI" if rs==24 else "MD")
                else:
                    text = "%s $v%02d,$v%02d,$v%02d.e%d"%({7:"vmudh",15:"vmadh"}[w&63],
                                                          vd,rd,rt,rs-24)
            elif w==0x1560ffb4:
                text = "bnez t3,0x10"
            elif w==13:
                ops.append("break")
                break
            else:
                raise ValueError(hex(w))
            ops.append(text)
        return {"start":hex(start),"ops":ops}

    result = {"stock":check_rsp("tb_pk_q8",
              "/Volumes/NVM/T64-build/v6-value-a12-20261228/obj/value_ucode.bin")}
    if "vp_start" in syms:
        result["paired"] = check_rsp("vp","obj/value_pair.bin")
    links = {}
    for s,(addr,n) in syms.items():
        if s.split(".")[0] not in ("observed_wait","tb_pk_project","tb_pk_drain",
              "check_q8","main","tb_pk_value_fold","fold_q8","tb_pk_value_parts"):
            continue
        stamps = 0
        code = at(addr,n)
        if s != "tb_pk_value_parts":
            for i in range(0,n,4):
                if struct.unpack_from(">I",code,i)[0]&0xffe0ffff == 0x40004800:
                    assert code[i+4:i+20]==bytes(16), (s,i)
                    stamps+=1
        links[s] = [hex(addr),n,stamps]
    result["links"] = links
    result["rows"] = [r for r in Path("ares.log").read_text().splitlines() if r.startswith("TBV")]
    return result

print(json.dumps(audit()))
'''


def issue(ops):
    code = decode("\n".join(ops))
    assert len(code) == 82 and code[79].instruction.branch and ops[-1] == "break"
    assert ops[:4] == ["addiu t0,zero,2048", "addiu t1,zero,0", "addiu t2,zero,2560",
                       "addiu t3,zero,8"]
    seq = list(code[:4])
    for i in range(8):
        seq.extend(replace(x, target_entry=(i > 0 and x.pc == 16),
                           taken=(i < 7 and x.instruction.branch)) for x in code[4:81])
    seq.append(code[-1])
    result = {}
    for profile in ("conservative_v1", "ares_registers_v2"):
        r = simulate_rsp(seq, pairing=profile)
        ops2 = Counter()
        for i, (a, b) in enumerate(zip(r.issue_cycles, r.issue_cycles[1:])):
            if a == b:
                ops2["+".join(t.instruction.op for t in seq[i:i+2])] += 1
        assert sum(ops2.values()) == r.dual_issues
        assert r.cycles == r.instructions-r.dual_issues+sum(r.stalls.values())
        result[profile] = dict(instructions=r.instructions, dual=r.dual_issues, pairs=ops2,
                               stalls=r.stalls, hazards=len(r.hazards), cycles=r.cycles,
                               cycles_per_band=r.cycles*24, packet_B_per_cycle=2176/r.cycles)
    return result


def score(rows, tag, plan):
    def fields(s):
        return {k: v if k == "arm" else int(v)
                for k, v in (f.split("=") for f in s.split(",")[2:])}

    assert rows[0] == tag+",BOOT,build="+tag.lower()+"29,aux=0,boot=0x03071240,final=0x03071240,drain=1"
    assert rows[-1] == tag+",END,cases=16,runs=5,bad=0,drain=1"
    assert [s.split(",")[1] for s in rows[1:-1]] == ["CASE"]*16+["PAIR"]*8+["WAIT"]*32
    assert all(s.startswith(tag+",") for s in rows)
    cases, arms, waits = [list(map(fields, group)) for group in
                           (rows[1:17], rows[17:25], rows[25:-1])]
    for i, arm in enumerate(arms):
        assert arm["k"] == i and arm["arm"] == plan[i] and arm["drain"] > 0
    for i, case in enumerate(cases):
        assert (case["id"], case["fmt"], case["rows"], case["bytes"], case["strip"]) == (
            i, 3, 64, 52224, 0)
        assert (case["before"], case["after"], case["prep"] > 0) == (4*(i%2), 4, i%2 == 0)
        case["warm"] = (case["t1"]+case["t4"])/2
        trace = waits[2*i:2*i+2]
        for j, obs in enumerate(trace, 2):
            assert (obs["id"], obs["k"], obs["n"], obs["dma"], obs["folds"]) == (i, j, 24, 51, 24)
            assert 0 < obs["final"] <= obs["fold"] and obs["lower"] <= obs["sum"]
            obs["other"] = case["t"+str(j)] - sum(obs[k] for k in ("sum", "dsum", "ready", "fold"))
            assert obs["other"] >= 0
        case["trace"] = {k:mean(o[k] for o in trace) for k in trace[0] if k not in ("id", "k")}
    summary = {}
    for label, odd in (("edges", 0), ("normal", 1)):
        s = summary[label] = {}
        for arm in sorted(set(plan)):
            sample = [cases[2*i+odd] for i, a in enumerate(plan) if a == arm]
            s[arm] = {k: mean(c[k] for c in sample) for k in ("t0", "prep", "warm")}
            s[arm]["traced"] = {k:mean(c["trace"][k] for c in sample) for k in sample[0]["trace"]}
        s["paired_warm_savings"] = [(cases[2*i+odd]["warm"]-cases[2*i+2+odd]["warm"])
                                    * (1 if plan[i] == "c" else -1) for i in range(0,8,2)]
    for i, a in enumerate(arms):
        # Synthetic cost composition, excluding the repeated warm trials
        # and oracle gaps. Do not claim a continuous elapsed interval.
        a["one_pass_sum"] = cases[2*i]["prep"] + cases[2*i]["t0"] + cases[2*i+1]["t0"] + a["drain"]
    return dict(summary=summary, cases=cases, arms=arms)


def main():
    results = {}
    for tag, root, plan in (("TBVF", pair.vf.BUILD, pair.vf.PLAN),
                            ("TBVP", pair.BUILD, pair.vf.PLAN.replace("f", "p"))):
        raw = json.loads(subprocess.check_output(
            ["fleet-ssh", "-C", root, "mac.local", "python3", "-B", "-"], input=AUDIT, text=True))
        rows = raw.pop("rows")
        for image in ("stock", "paired"):
            if image in raw:
                raw[image]["tick"] = issue(raw[image].pop("ops"))
        results[tag] = dict(root=root, **raw, **score(rows, tag, plan))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
