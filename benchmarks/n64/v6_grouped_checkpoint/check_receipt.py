"""Validate V6GP ordered joins. All timings are observed Count intervals."""
import argparse
import json
from pathlib import Path

ARMS = "cggccgcggc"
END = "V6GP,END,mode=boot,cases=10,errors=0,restored=1"


def validate(lines, *, physical=True):
    if isinstance(lines, str):
        lines = lines.splitlines()
    rows = iter(line.strip() for line in lines if line.startswith("V6GP,"))

    def take(tag, keys, **expected):
        line = next(rows, "")
        fields = line.split(",")
        if fields[:2] != ["V6GP", tag] or len(fields) != len(keys.split())+2:
            raise ValueError(f"bad {tag} row: {line}")
        result = {}
        for k, field in zip(keys.split(), fields[2:]):
            name, value = field.split("=", 1)
            if name != k:
                raise ValueError(f"missing {k}")
            v = value if k in ("mode", "arm", "arms", "build") else int(value, 0)
            if isinstance(v, int) and not 0 <= v <= 0xffffffff:
                raise ValueError(f"range {k}")
            if k in expected and v != expected[k]:
                raise ValueError(f"{tag}.{name}={v}")
            result[k] = v
        return result

    image = take("IMAGE", "mode boot aux ok", mode="boot", aux=int(physical), ok=1)
    boot = image["boot"]
    if physical and boot != 0x03071240:
        raise ValueError("unexpected physical boot tuple")
    take("BOOT", "build memory schema cases", build="v6gp28", memory=8388608, schema=1, cases=10)
    take("PLAN", "arms rows cols tiles cut high low cart_high cart_low dram", arms=ARMS, rows=64,
         cols=512, tiles=16, cut=32, high=14336, low=12544, cart_high=0x100a0000,
         cart_low=0x1009cf00, dram=0x600040)
    if not all(take("PREP", "repack_act imem").values()):
        raise ValueError("zero preparation")
    cases = []
    for i, arm in enumerate(ARMS):
        profile = take("PROFILE", "id mode boot data restored window ok", id=i, mode="boot",
                       boot=boot, data=boot, restored=boot, ok=1)
        case = take("CASE", "id arm warm hit total", id=i, arm=arm, warm=int(i >= 2))
        stamp = take("STAMP", "id start work_start seam probe_lo probe_hi resume work_end end", id=i)
        idle = take("IDLE", "id first second", id=i)
        pi = take("PI", "id high_issue high_len high_wr high_join low_issue low_len low_wr low_join "
                  "probe terminal ack_mid ack_end", id=i, high_wr=14335, low_wr=12543,
                  ack_mid=642816, ack_end=669696)
        take("CHECK", "id raw_bad logit_bad guard_bad dmem_bad input_bad pi_bad ok",
             id=i, raw_bad=0, logit_bad=0, guard_bad=0, dmem_bad=0, input_bad=0, pi_bad=0, ok=1)
        hit = not (pi["probe"] & 3)
        if case["hit"] != int(hit) or (pi["probe"] | pi["terminal"]) & ~11:
            raise ValueError(f"status or decision {i}")
        a, b = ("low", "high") if arm == "g" else ("high", "low")
        cut = arm == "g" or hit
        handoff = ["first", a+"_join", b+"_issue", b+"_len"]
        order = ["start", a+"_issue", a+"_len", "work_start", "seam", "probe_lo", "probe_hi"]
        if cut:
            order += handoff
        order += ["resume", "work_end"]
        if not cut:
            order += handoff
        order += ["second", b+"_join", "end"]
        raw = {**stamp, **idle, **pi}
        t = {k: (raw[k]-stamp["start"]) & 0xffffffff for k in order}
        if not (t["end"] == case["total"] < profile["window"] < 2**31) or any(
                t[x] >= t[y] for x, y in zip(order, order[1:])):
            raise ValueError(f"chronology {i}")
        work = t["seam"]-t["work_start"]+t["work_end"]-t["resume"]
        seam = t["resume"]-t["seam"]
        tail = t["end"]-t["work_end"]
        # DMA may finish under compute. These are upper bounds to observation,
        # and polling includes host work. Never sum them with critical wall.
        cases.append(dict(**case, work=work, seam=seam, tail=tail, front=t["work_start"],
                          probe=t["probe_hi"]-t["probe_lo"],
                          handoff=t[b+"_len"]-t["first"],
                          first_poll=t["first"]-t["probe_hi" if cut else "work_end"],
                          second_poll=t["second"]-t["work_end" if cut else b+"_len"],
                          low_observed=t["first" if a=="low" else "second"]-t["low_len"],
                          high_observed=t["first" if a=="high" else "second"]-t["high_len"]))
    if next(rows, "") != END or next(rows, None) is not None:
        raise ValueError("terminal")
    pairs = []
    for i in range(2, 10, 2):
        c, g = sorted(cases[i:i+2], key=lambda row: row["arm"])
        pairs.append({k: g[k]-c[k] for k in c if k not in ("id", "arm", "warm", "hit")})
    return dict(image=image, cases=cases, grouped_minus_control=pairs)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("receipt", type=Path)
    cli.add_argument("--ares", action="store_true")
    args = cli.parse_args()
    print(json.dumps(validate(args.receipt.read_text(), physical=not args.ares), indent=2))
