"""Check the matched signed head pipeline and separate its Count intervals."""
import argparse
import json
from pathlib import Path
from statistics import median

IMPL = "dppddppdpddppddp"
ARMS = "iiiiaaaaaaaaiiii"
FIELDS = ("issue", "prime", "body", "drain", "epilogue", "work", "tail", "total", "imem")
STAMPS = ("start", "work_start", "prime_end", "tail_start", "sp_end", "work_end", "end")
CHECKS = ("raw_bad", "logit_bad", "guard_bad", "dmem_bad", "input_bad", "pi_bad")


def decode(lines, mode):
    records = []
    for line in lines:
        if line.startswith("V6HP,"):
            _, tag, *fields = line.strip().split(",")
            records.append((tag, dict(field.split("=", 1) for field in fields)))
    assert len(records) == 5 + 16*5
    assert [tag for tag, _ in records[:4]] == ["IMAGE", "BOOT", "PLAN", "PREP"]
    image, boot, plan, prep = [row for _, row in records[:4]]
    assert image["mode"] == mode and image["ok"] == "1"
    assert boot == dict(build="v6headpipe28", memory="8388608", schema="1", cases="16")
    assert plan == dict(impl=IMPL, arms=ARMS, rows="104", tiles="39",
                        cart="0x100a1000", dram="0x00600040")
    assert (prep["shape"],prep["scale"],prep["bytes"]) == ("head6","signed","65520")
    assert records[-1] == ("END", dict(mode=mode,cases="16",errors="0",restored="1"))
    cases = []
    for i in range(16):
        rows = records[4+5*i:9+5*i]
        assert [tag for tag, _ in rows] == ["PROFILE", "CASE", "STAMP", "PI", "CHECK"]
        prof, case, stamp, pi, check = [row for _, row in rows]
        assert all(row["id"] == str(i) for _, row in rows)
        impl, arm = IMPL[i], ARMS[i]
        assert (case["shape"],case["scale"],case["impl"],case["arm"]) == ("head6","signed",impl,arm)
        assert int(case["warm"]) == (i != 0) and case["tiles"] == "39"
        assert 0 < int(case["imem"]) <= int(case["setup"])
        assert prof["ok"] == "1" and prof["mode"] == mode and prof["restored"] == prof["boot"]
        if mode == "image_c":
            assert int(prof["data"],0) == 0xf0028
            for key, word in (("fast_on",0x5b06),("fast_end",0x5b06),("fast_off",0x5b00)):
                assert int(prof[key],0)>>16 == word
        else:
            assert prof["data"] == prof["boot"]
        start = int(stamp["start"])
        offsets = [(int(stamp[key])-start)&0xffffffff for key in STAMPS]
        assert offsets == sorted(offsets)
        _, ws, ps, ts, sp, we, end = offsets
        assert [int(case[key]) for key in ("issue","work","tail","total")] == [ws,we-ws,end-we,end]
        assert 0 < end <= int(prof["window"])
        assert all(int(pi[key],0)&4 == 0 for key in ("first","last","final"))
        assert int(pi["final"],0)&3 == 0
        if arm == "a":
            assert case["bytes"] == "65520" and pi["wr_len"] == "65519"
            assert 0 <= int(pi["len"]) <= int(pi["len_end"]) <= ws
            assert 0 < int(pi["idle_hi"]) <= end
            if pi["busy"] == "1":
                assert int(pi["len"]) <= int(pi["busy_lo"]) <= int(pi["idle_hi"])
        else:
            assert case["bytes"] == "0"
            assert all(pi[k] == "0" for k in ("wr_len","len","len_end","busy","busy_lo","idle_hi"))
        assert check["ok"] == "1" and check["raw"] == "312" and check["logits"] == "104"
        assert all(check[k] == "0" for k in CHECKS)
        cases.append(dict(impl=impl, arm=arm, issue=ws, prime=ps-ws,
                          body=ts-ps, drain=sp-ts, epilogue=we-sp,
                          work=we-ws, tail=end-we, total=end, imem=int(case["imem"])))
    paired = {}
    for arm, indices in (("i", (0,2,12,14)), ("a", (4,6,8,10))):
        pairs = [sorted(cases[i:i+2],key=lambda c:c["impl"]) for i in indices]
        paired[arm] = {field: [dual[field]-pipeline[field] for dual,pipeline in pairs]
                       for field in FIELDS}
    return dict(mode=mode, cases=cases, active_bytes=8*65520,
                pairs_control_minus_pipeline=paired, median={
                    impl+arm: {f:median(c[f] for c in cases if c["impl"] == impl and c["arm"] == arm)
                               for f in FIELDS}
                    for impl in "dp" for arm in "ia"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--mode", default="fallback", choices=("fallback","image_c"))
    args = parser.parse_args()
    print(json.dumps(decode(args.receipt.read_text().splitlines(),args.mode), indent=2))
