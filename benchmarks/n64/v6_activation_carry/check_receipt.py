"""Check V6AD receipts and export raw Count deltas plus solver inputs."""
import argparse
import json
from pathlib import Path
from statistics import median

ORDER = "saassaas"
CHECKS = ("pi_bad","activation_bad","dram_bad","coefficient_bad","guard_bad")


def number(row, key):
    return int(row[key],0)


def delta(lo, hi):
    return (hi-lo)&0xffffffff


def decode(lines, mode):
    records = iter((f[1],dict(word.split("=",1) for word in f[2:]))
                   for line in lines if line.startswith("V6AD,")
                   for f in [line.strip().split(",")])

    def take(tag):
        found,row = next(records)
        assert found == tag, (found,tag)
        return row

    image = take("IMAGE")
    assert image["mode"] == mode and image["ok"] == "1"
    assert take("BOOT") == dict(build="v6ad28",memory="8388608",schema="1",cases="16")
    assert take("PLAN") == dict(order=ORDER,shapes="46",pairs="4",warm_pairs="1")
    cases = []
    for i in range(16):
        window,row,check = take("PROFILE"),take("CASE"),take("CHECK")
        assert all(r["id"] == str(i) and r.get("ok","1") == "1" for r in (window,row,check))
        assert window["mode"] == mode and window["boot"] == window["restored"]
        if mode == "image_c":
            assert number(window,"data") == 0xf0028
            assert [number(window,k)>>16 for k in ("fast_on","fast_end","fast_off")] == [0x5b06,0x5b06,0x5b00]
        else:
            assert window["data"] == window["boot"]
        j = i%8
        shape,src,bytes_in = (6,0x10081000,26880) if i >= 8 else (4,0x100c1000,18944)
        arm = ORDER[j]
        assert (number(row,"shape"),row["arm"],number(row,"warm")) == (shape,arm,int(j>=2))
        assert [number(row,k) for k in ("src","dst","bytes","wr_len")] == [src,0x600040,bytes_in,bytes_in-1]
        assert all(number(check,k) == 0 for k in CHECKS)
        order = ("prep_start","prep_end","issue_start","len_end") if arm == "s" else (
                 "issue_start","len_end","prep_start","prep_end")
        stamps = {k:delta(number(row,"start"),number(row,k))
                  for k in (*order,"join_start","idle_end","end")}
        assert list(stamps.values()) == sorted(stamps.values())
        assert 0 < stamps["end"] <= number(window,"window")
        issue_status,join_status = (number(row,k) for k in ("issue_status","join_status"))
        assert issue_status&7 == 0 and join_status&4 == 0
        cases.append(dict(shape=shape,arm=arm,warm=j>=2,bytes=bytes_in,
            issue_status=issue_status,join_status=join_status,
            prep=stamps["prep_end"]-stamps["prep_start"],
            to_len=stamps["len_end"]-stamps["issue_start"],
            lead=stamps["prep_start"]-stamps["issue_start"] if arm == "a" else None,
            len_to_prep=stamps["prep_start"]-stamps["len_end"] if arm == "a" else None,
            prep_to_join=stamps["join_start"]-stamps["prep_end"],
            pre_poll=stamps["join_start"]-max(stamps["prep_end"],stamps["len_end"]),
            wait=stamps["idle_end"]-stamps["join_start"],
            join=stamps["end"]-stamps["idle_end"],
            len_to_idle_hi=stamps["idle_end"]-stamps["len_end"],
            total=stamps["end"], stamps=stamps))
    assert take("END") == dict(mode=mode,cases="16",errors="0",restored="1")
    assert next(records,None) is None
    shapes = {}
    for i,shape in ((0,4),(8,6)):
        pairs = [sorted(cases[j:j+2],key=lambda r:r["arm"],reverse=True) for j in range(i+2,i+8,2)]
        serial,active = zip(*pairs)
        shapes[shape] = dict(
            serial_minus_active={k:[s[k]-a[k] for s,a in pairs] for k in (
                "total","wait","join","prep","to_len","len_to_idle_hi")},
            down_activation=median(c["prep"] for c in serial),
            activation_carry=dict(active=median(c["prep"] for c in active),
                                  **{k:median(c[k] for c in active) for k in ("to_len","lead","join")}),
            active_pre_poll=median(c["pre_poll"] for c in active),
            active_busy_at_join=sum(bool(c["join_status"]&3) for c in active))
    return dict(mode=mode,shapes=shapes,cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt",type=Path)
    parser.add_argument("--mode",default="fallback",choices=("fallback","image_c"))
    args = parser.parse_args()
    print(json.dumps(decode(args.receipt.read_text().splitlines(),args.mode),indent=2))
