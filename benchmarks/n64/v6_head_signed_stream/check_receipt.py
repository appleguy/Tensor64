"""Validate V6HS geometry, receipts and paired outcomes without timing inference."""
import argparse
import json
from pathlib import Path
from statistics import median

IMPL = "dppdpddpdd"
ARMS = "bbbbbbbbtt"
CLOCKS = ("prep", "pi_open", "pi_join", "work", "prime", "drain", "select", "total")
ZERO = ("raw_bad", "logit_bad", "guard_bad", "dmem_bad", "len_bad")


def number(row, key):
    return int(row[key], 0)


def delta(start, end):
    return (end-start) & 0xffffffff


def geometry(arm, band):
    if arm == "t":
        assert band == 0
        return 0x102afff0, 0x620040, 45360
    assert 0 <= band < 16
    return 0x101a0000+band//2*0x20000+band%2*65520, 0x600040+band%2*0x20000, 65520


def address(row, arm, b):
    src, dst, size = geometry(arm,b)
    assert [number(row,k) for k in ("src","dst","bytes","wr_len")] == [src,dst,size,size-1]
    assert src//0x20000 == (src+size-1)//0x20000


def profile(row, scope, idx, mode):
    assert (row["scope"],number(row,"id"),row["mode"],row["ok"]) == (scope,idx,mode,"1")
    assert row["boot"] == row["restored"]
    if mode == "image_c":
        assert number(row,"data") == 0xf0028
        assert [number(row,k)>>16 for k in ("fast_on","fast_end","fast_off")] == [0x5b06,0x5b06,0x5b00]
    else:
        assert row["data"] == row["boot"]


def decode(lines, mode):
    rows = iter((fields[1],dict(f.split("=",1) for f in fields[2:]))
                for line in lines if line.startswith("V6HS,")
                for fields in [line.strip().split(",")])

    def take(tag):
        actual, row = next(rows)
        assert actual == tag, (actual, tag)
        return row

    image = take("IMAGE")
    assert image["mode"] == mode and image["ok"] == "1"
    assert take("BOOT") == dict(build="v6hss28",memory="8388608",schema="1",cases="10")
    assert take("PLAN") == dict(impl=IMPL,arms=ARMS,rows="104",bands="16",bytes="1048320")
    claim = number(take("INIT"),"claim")
    assert claim > 0
    cases = []
    winners = {}
    for i,(arm,impl) in enumerate(zip(ARMS,IMPL)):
        window = take("PROFILE")
        profile(window,"case",i,mode)
        case = take("CASE")
        assert (number(case,"id"),case["arm"],case["impl"]) == (i,arm,impl)
        nb, rows_in = (16,104) if arm == "b" else (1,72)
        assert [number(case,k) for k in ("bands","cmds","rows","bytes")] == [nb,nb,nb*rows_in,nb*rows_in*630]
        assert 0 < number(case,"imem") <= number(case,"setup")
        start = number(case,"start")
        clocks = {k:number(case,k) for k in CLOCKS}
        assert clocks["total"] == delta(start,number(case,"end"))
        assert 0 < clocks["total"] <= number(window,"window")
        assert clocks["prime"] + clocks["drain"] <= clocks["work"]
        clocks["remainder"] = clocks["total"]-sum(clocks[k] for k in ("prep","pi_open","pi_join","work","select"))
        assert clocks["remainder"] >= 0
        sampled = {}
        for b in ([0,1,15] if arm == "b" else [0]):
            row = take("BAND")
            assert (number(row,"id"),number(row,"b")) == (i,b)
            address(row,arm,b)
            ticks = {k:delta(start,number(row,k)) for k in (
                "issue_start","len_end","issue_end","join_start","join_end","work_start",
                "prime_end","tail_start","sp_end","work_end","select_end")}
            assert list(ticks.values()) == sorted(ticks.values())
            assert ticks["select_end"] <= clocks["total"]
            assert number(row,"issue_status")&7 == 0 and number(row,"join_status")&4 == 0
            sampled[b] = ticks | {"join_status":number(row,"join_status")}
        if arm == "b":
            assert sampled[0]["join_end"] <= sampled[1]["issue_start"]
            assert sampled[1]["issue_end"] <= sampled[0]["work_start"]
            assert sampled[0]["select_end"] <= sampled[1]["join_start"]
        check = take("CHECK")
        assert check["id"] == str(i) and check["ok"] == "1" and all(number(check,k) == 0 for k in ZERO)
        winner = (number(check,"argmax"),check["logit_bits"])
        assert 0 <= winner[0] <= 1663 if arm == "b" else 31928 <= winner[0] <= 31999
        assert winners.setdefault(arm,winner) == winner
        cases.append(dict(arm=arm,impl=impl,**clocks,bands=sampled))
    aliases = []
    for i in range(17):
        arm, b = ("t",0) if i == 16 else ("b",i)
        profile(take("PROFILE"),"transport",i,mode)
        row = take("TRANSPORT")
        address(row,arm,b)
        assert (number(row,"id"),row["arm"],number(row,"b"),number(row,"bad")) == (i,arm,b,0)
        assert 0 < number(row,"alias_changed") <= (216 if arm == "t" else 312)
        aliases.append(number(row,"alias_changed"))
    assert take("END") == dict(mode=mode,cases="10",errors="0",restored="1")
    assert next(rows,None) is None
    pairs = [sorted(cases[i:i+2],key=lambda c:c["impl"]) for i in (0,2,4,6)]
    paired = {k:[d[k]-p[k] for d,p in pairs] for k in (*CLOCKS,"remainder")}
    return dict(mode=mode, claim=claim, cases=cases, winners=winners, alias_changes=aliases,
                d_minus_p=paired, median_d_minus_p={k:median(v) for k,v in paired.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt",type=Path)
    parser.add_argument("--mode",default="fallback",choices=("fallback","image_c"))
    args = parser.parse_args()
    print(json.dumps(decode(args.receipt.read_text().splitlines(),args.mode),indent=2))
