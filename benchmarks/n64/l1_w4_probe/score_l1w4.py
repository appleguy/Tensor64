"""Replay a W4 log without synthesizing missing operations or promoting Ares timings."""
from pathlib import Path
import argparse
from hashlib import sha256
import json
from statistics import median

HZ = 46_875_000
MODES = ("kernel", "resident", "short", "long", "cpu_last", "pi_last")
FIELDS = ("trial", "mode", "fast", "id", "pack", "setup", "first", "active", "cpu",
          "ready", "wait", "total", "length", "pi_start", "boot", "phase", "restore", "hash")


def sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def check(log, rom, *, console_session=None, with_rows=False):
    if not __debug__:
        raise RuntimeError("verification requires assertions")
    body = rom.read_bytes()
    digest = sha256(body).hexdigest()
    lines = log.read_text().splitlines()
    assert [x for x in lines if x.startswith("ROM_SHA256=")] == ["ROM_SHA256=" + digest]
    ares = [x[12:] for x in lines if x.startswith("ARES_SHA256=")]
    assert not any(x.startswith(("ERROR,", "T64BENCH,CRASH", "CEIL,", "PANEL,")) for x in lines)
    if console_session is not None:
        assert console_session and not ares
        assert lines[:2] == ["T64RUNNER,SESSION,id=" + console_session, "ROM_SHA256=" + digest]
    else:
        assert len(ares) == 1 and len(ares[0]) == 64 and int(ares[0], 16)
        assert not any(x.startswith("T64RUNNER,SESSION") for x in lines)

    guest = [l.split(",") for l in lines if l.startswith("WFOUR,")]
    assert len(guest) in (290,291,580,581,866,869)
    start, done = guest[0], guest[-1]
    v = start[2]
    assert v in ("1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11") and f"WFOUR,START,{v},E3fix-ceea59df,".encode() in body
    assert start[:4] == ["WFOUR", "START", v, "E3fix-ceea59df"]
    stream = v in ("5", "6", "7", "8", "9", "10", "11")
    split = v in ("6", "7", "8", "9", "10", "11")
    if v in ("8","9","10","11"):
        assert guest[1] == ["WFOUR", "GUARD", "7"]
        guest = guest[:1] + guest[2:]
    if v=="10":
        assert len(guest)==868 and guest[2][:2]==["WFOUR","WIDE"] and len(guest[2])==4
        wide,wide_fnv=guest[2][2:]
        assert len(wide)==64 and int(wide,16) and wide.encode() in body
        assert len(wide_fnv)==8 and 0 < int(wide_fnv,16) < 2**32
        refined=guest[3:-1:3]
        assert len(refined)==288
        guest=guest[:2]+[row for j,row in enumerate(guest[3:-1]) if j%3]+guest[-1:]
    if v=="11":
        assert len(guest)==580 and guest[2][:2]==["WFOUR","CORR"] and len(guest[2])==5
        patch,oracle,shift=guest[2][2:]
        assert all(len(x)==64 and int(x,16) and x.encode() in body for x in [patch,oracle])
        assert 1 <= int(shift) <= 23
        guest=guest[:2]+guest[3:]
    mixtures = {}
    if v in ("9","10","11"):
        assert len(guest)==579 and guest[1][:2]==["WFOUR","CHAIN"] and len(guest[1])==3
        chain = guest[1][2]
        assert len(chain)==64 and int(chain,16) and chain.encode() in body
        pair_data = guest[2:-1:2]
        guest = guest[:1] + guest[3:-1:2] + guest[-1:]
    trials = 9 if v == "7" else 3
    assert len(guest) == trials*96 + 2
    assert start[6:] == ["792576" if stream else "264192" if v == "4" else "132096", str(trials), "8", "1"]
    assert len(start[4]) == 64 and int(start[4], 16) and start[4].encode() in body
    assert len(start[5]) == 8 and int(start[5], 16)
    assert done[:6] == ["WFOUR", "DONE", v, "1", str(trials*96), "1" if split else "6" if stream else "8" if v == "4" else "16"] and len(done) == 7
    assert int(done[6], 16) & 13 == 1
    rows = []
    signatures = {}
    expected = [(t, (k+2*t) % 6, (j+t+z) & 1, (j+t) % 8)
                for t in range(trials) for k in range(6) for j in range(8) for z in range(2)]
    boots = set()
    for record, key in zip(guest[1:-1], expected, strict=True):
        assert record[:2] == ["WFOUR", "R"] and len(record) == (26 if stream else 20)
        d = dict(zip(FIELDS, (int(v, 16 if i >= 14 else 10)
                              for i, v in enumerate(record[2:20])), strict=True))
        assert tuple(d[k] for k in FIELDS[:4]) == key
        if v in ("9","10","11"):
            mix = pair_data[len(rows)]
            assert len(mix)==8 and mix[:2]==["WFOUR","MIX"]
            assert tuple(map(int,mix[2:6])) == key
            d["mix_ticks"] = int(mix[6])
            assert 0 < d["mix_ticks"] <= d["ready"] - d["active"] - d["pack"] - d["setup"]
            assert len(mix[7])==8 and 0 <= int(mix[7],16) < 2**32
            name = f'{d["fast"]}-{d["id"]}'
            if v=="11":
                d["correction"]=("original","byte","ld")[d["mode"]%3]
                if d["mode"]%3:
                    name="patch-"+name
            assert mixtures.setdefault(name,mix[7])==mix[7]
        mode = d["mode"]
        if v=="10":
            obs=refined[len(rows)]
            assert len(obs)==8 and obs[:2]==["WFOUR","F128"]
            assert tuple(map(int,obs[2:6]))==key
            u1,u2=map(int,obs[6:])
            if mode%3:
                assert min(u1,u2)>0
            else:
                assert u1==u2==0
            assert u1+u2 <= d["ready"]-d["active"]-d["pack"]-d["setup"]-d["mix_ticks"]
            d.update(u1=u1,u2=u2,order=("recorded","front","under_up")[mode%3])
        if v in ("3","4"):
            d["variant"] = (d["trial"] + mode + d["id"]) % 3
        assert all(0 <= d[k] <= d["total"] for k in FIELDS[4:12])
        assert 0 < d["first"] < d["active"] <= d["ready"] < HZ
        assert d["total"] == d["ready"] + d["wait"] < HZ
        assert d["ready"] >= d["active"] + d["pack"] + d["setup"]
        if stream:
            fields = ("tiles", "banks", "requests", "inflight_issue", "status_or", "initial")
            d.update(zip(fields, [int(x, 16 if i >= 4 else 10) for i,x in enumerate(record[20:])], strict=True))
            width = mode + 7
            banks = 3 if mode < 2 else 2
            requests = 6*((16+width-1)//width)
            if v in ("10","11"):
                width,banks,requests = 12,2,12+(mode>=3)
            elif split:
                width, banks, requests = ((7,2,18),(7,3,18),(12,2,12),
                                          (12,2,13),(12,2,18),(8,2,18))[mode]
            assert (d["tiles"], d["banks"], d["requests"]) == (width*8, banks, requests)
            assert 0 <= d["inflight_issue"] <= (d["requests"] - 2 if banks == 3 else 0)
            assert 0 <= d["status_or"] < 16 and not d["status_or"] & 4
            assert 0 <= d["initial"] < 16 and not d["initial"] & 3
            assert d["length"] == 792576 and d["pi_start"] == 0
            assert 0 < d["cpu"] < d["active"] and d["pack"] and d["setup"] and d["wait"]
        else:
            assert (d["cpu"] == 0) == (mode == 0)
            assert d["length"] == (74304 if mode == 3 or (v != "1" and mode == 5) else 16512 if mode >= 2 else 0)
        if stream or mode >= 2:
            boots.add(d["boot"])
            assert d["phase"] == 0x000f0305 and d["restore"] == d["boot"]
            if stream:
                assert d["pi_start"] == 0
            elif v != "1" and mode in (4, 5):
                assert 0 <= d["pi_start"] < d["pack"]
            else:
                if v == "4":
                    # Pack is the sum over all commands. The PI start follows
                    # only the first conversion and precedes the next commands.
                    assert 0 < d["pi_start"] <= d["ready"]
                else:
                    assert d["pack"] <= d["pi_start"] <= d["ready"]
            if v == "1" and mode == 5:
                assert d["pi_start"] >= d["active"] + d["pack"]
            else:
                assert d["pi_start"] <= d["ready"] - d["active"]
        else:
            assert not any(d[k] for k in ("boot", "restore", "phase", "pi_start"))
        k = str(d["fast"]) + "-" + str(d["id"])
        assert signatures.setdefault(k, f'{d["hash"]:08x}') == f'{d["hash"]:08x}'
        rows.append(d)
    assert len(boots) == 1 and len(signatures) == 16
    assert any(signatures[f"0-{i}"] != signatures[f"1-{i}"] for i in range(8))

    result = dict(evidence="PHYS" if console_session else "EMU", count_hz=HZ, log_sha=sha(log),
                  rom_sha=digest, ares_sha=None if console_session else ares[0],
                  fixture=start[4], panel_fnv=start[5], phase="000f0305", signatures=signatures,
                  trials=len(rows), checked_i32=(3072 if stream else 1024 if v == "4" else 512)*len(rows), modes={})
    modes = MODES
    if v != "1":
        modes = MODES[:4] + ("early_short", "early_long")
        result["input"] = "fp32"
    variants = ("control", "cde", "wide") if v == "3" else ("",)
    if v == "4":
        variants = ("separate", "reuse", "fused")
        result.update(weights=264192, output_rows=1024, macs=524288)
    if v in ("3","4"):
        result["variant_rule"] = "(trial+mode+id)%3"
    if stream:
        assert len({d["initial"] for d in rows}) == 1
        modes = ("56x3", "64x3", "72x2", "80x2", "88x2", "96x2")
        if split:
            modes = ("56x2", "56x3", "96x2", "96-24-8-last", "96-24-8-all", "64-48-16-all")
        if v in ("8","9","10","11"):
            result.update(guard="add-xor-byte8", proof=7, checks=sum(d["requests"] for d in rows))
        if v in ("9","10","11"):
            assert len(mixtures)==(32 if v=="11" else 16) and any(mixtures[f"0-{i}"]!=mixtures[f"1-{i}"] for i in range(8))
            result.update(chain=chain, mixture_signatures=mixtures,
                          checked_float_chain=len(rows)*(1024+512))
        if v == "11":
            modes=tuple(x+"-"+y for x in ("96x2","96-24-8-last") for y in ("original","byte","ld"))
            assert all(mixtures[k]!=mixtures["patch-"+k] for k in signatures)
            result.update(patch=patch,patch_oracle=oracle,patch_shift=int(shift),
                          corrected_f32=512*sum(bool(d["mode"]%3) for d in rows))
        if v == "10":
            modes=tuple(x+"-"+y for x in ("96x2","96-24-8-last") for y in ("recorded","front","under_up"))
            live=sum(bool(row["mode"]%3) for row in rows)
            assert live==192
            result.update(refine=wide,refine_fnv=wide_fnv,refine_i32=live*1536,refine_f32=live*1024,
                          refine_macs=2*3*512*128,refine_bytes=99072)
        if v == "7":
            result["diagnostic"] = "per-fragment gold comparison, do not price throughput"
        result.update(weights=792576, output_rows=3072, macs=6*512*512,
                      initial=rows[0]["initial"], status_or=sorted({d["status_or"] for d in rows}))
    for a, variant in enumerate(variants):
        for f in (0, 1):
            for i, mode in enumerate(modes):
                group = [d for d in rows if d["mode"] == i and d["fast"] == f and d.get("variant", 0) == a]
                assert len(group) == (trials*8) // len(variants)
                assert {d["id"] for d in group} == set(range(8))
                fields = {k: median(d[k] for d in group) for k in FIELDS[4:12]}
                key = (variant+"-" if variant else "") + ("fold16-" if f else "exact-") + mode
                result["modes"][key] = dict(fields, min_total=min(d["total"] for d in group),
                                            max_total=max(d["total"] for d in group))
    if with_rows:
        result["rows"] = rows
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("log", type=Path)
    p.add_argument("rom", type=Path)
    a = p.parse_args()
    print(json.dumps(check(a.log, a.rom), indent=2))
