"""Validate the V6G48 receipt and expose whole-wall/segment contrasts."""
import argparse
import json
from pathlib import Path
from statistics import median

ARMS = "usccsusuccus"


def decode(lines, mode):
    rows = iter((fields[1], dict(item.split("=", 1) for item in fields[2:]))
                for line in lines if line.startswith("V6G48,")
                for fields in [line.rstrip().split(",")])

    def take(tag, **fields):
        actual, row = next(rows, ("EOF", {}))
        if actual != tag or any(row.get(k) != str(v) for k, v in fields.items()):
            raise ValueError((tag, fields, actual, row))
        return row

    def number(row, key):
        return int(row[key], 0)

    def order(*items):
        if list(items) != sorted(items) or items[-1] >= 0x80000000:
            raise ValueError(f"bad Count chronology: {items}")

    take("IMAGE", mode=mode, ok=1)
    take("BOOT", build="v6g4828", memory=8388608, schema=1, cases=12)
    take("PLAN", arms=ARMS, rows=64, cols=768, tiles=24, cut=48, prefix=17408,
         suffix=11008, cart_prefix="0x1009bc00", cart_suffix="0x100a0000",
         dram="0x00600040", ack_start=170496)
    prep = take("PREP")
    if not all(number(prep,k) > 0 for k in ("repack_act","imem")):
        raise ValueError("missing preparation clocks")

    cases = []
    for i, arm in enumerate(ARMS):
        profile = take("PROFILE", id=i, mode=mode, ok=1)
        if profile["restored"] != profile["boot"]:
            raise ValueError(f"profile restoration {i}")
        if mode == "image_c":
            if number(profile,"data") != 0xf0028 or [
                number(profile,k) >> 16 for k in ("fast_on","fast_end","fast_off")
            ] != [0x5b06,0x5b06,0x5b00]:
                raise ValueError(f"FAST status {i}")
        elif profile["data"] != profile["boot"]:
            raise ValueError(f"fallback profile {i}")

        case = take("CASE", id=i, arm=arm, warm=int(i>=3))
        stamp = take("STAMP", id=i)
        pi = take("PI", id=i, prefix_wr=17407, suffix_wr=11007, ack_mid=187904, ack_end=198912)
        take("CHECK", id=i, raw_bad=0, logit_bad=0, guard_bad=0, dmem_bad=0,
             input_bad=0, pi_bad=0, ok=1)
        if any(number(pi,k)&4 for k in ("probe","terminal")):
            raise ValueError(f"PI error {i}")
        start = number(stamp,"start")

        def at(row,key):
            return (number(row,key)-start) & 0xFFFFFFFF

        prefix = [at(pi,"prefix_"+k) for k in ("issue","len","idle","join")]
        suffix = [at(pi,"suffix_"+k) for k in ("issue","len","idle","join")]
        work_start, work_end, end = (at(stamp,k) for k in ("work_start","work_end","end"))
        order(0,*prefix,*suffix,end,number(profile,"window"))
        order(prefix[1],work_start,work_end,end)
        if end != number(case,"total"):
            raise ValueError(f"wrong wall {i}")
        hit = arm == "c" and not number(pi,"probe")&3
        if number(case,"hit") != hit:
            raise ValueError(f"wrong hit flag {i}")

        seam_cost = first_work = last_work = 0
        if arm == "u":
            if any(number(stamp,k) for k in ("seam","resume")):
                raise ValueError("unsliced checkpoint")
        else:
            seam,resume = (at(stamp,k) for k in ("seam","resume"))
            order(work_start,seam,resume,work_end)
            seam_cost,first_work,last_work = resume-seam,seam-work_start,work_end-resume
        if arm == "c":
            probe_lo,probe_hi = (at(stamp,k) for k in ("probe_lo","probe_hi"))
            order(seam,probe_lo,probe_hi,resume)
            if hit:
                order(probe_hi,prefix[2],prefix[3],suffix[1],resume)
        elif any((number(stamp,"probe_lo"),number(stamp,"probe_hi"),number(pi,"probe"))):
            raise ValueError(f"control probed {i}")
        if not hit:
            order(work_end,prefix[2])
        order(work_end,suffix[2])
        cases.append(dict(id=i,arm=arm,hit=int(hit),total=end,setup=work_start,
                          work=work_end-work_start-seam_cost,seam=seam_cost,
                          first_work=first_work,last_work=last_work,
                          terminal=end-work_end,prefix_open=prefix[1]-prefix[0],
                          prefix_retire=prefix[3]-prefix[2],suffix_open=suffix[1]-suffix[0],
                          suffix_retire=suffix[3]-suffix[2]))
    take("END", mode=mode, cases=12, errors=0, restored=1)
    if next(rows,None):
        raise ValueError("unexpected trailing records")
    # Each mirrored triplet has one of each arm. Include misses.
    contrasts = []
    for i in range(0,len(cases),3):
        triplet = {c["arm"]:c for c in cases[i:i+3]}
        contrasts.append({f"{a}_minus_{b}": {
            k: triplet[a][k]-triplet[b][k] for k in ("total","work","seam","terminal")
        } for a,b in (("c","s"),("s","u"),("c","u"))})
    return dict(mode=mode, prep=prep, cases=cases, contrasts=contrasts,
                arm_hits={arm:sum(c["hit"] for c in cases if c["arm"]==arm) for arm in "usc"},
                median_total={arm:median(c["total"] for c in cases if c["arm"]==arm) for arm in "usc"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt",type=Path)
    parser.add_argument("--mode",default="fallback",choices=("fallback","image_c"))
    args = parser.parse_args()
    print(json.dumps(decode(args.receipt.read_text(errors="replace").splitlines(),args.mode),indent=2))
