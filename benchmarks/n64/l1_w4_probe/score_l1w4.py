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
    assert len(guest) == 290
    start, done = guest[0], guest[-1]
    v = start[2]
    assert v in ("1", "2", "3", "4") and f"WFOUR,START,{v},E3fix-ceea59df,".encode() in body
    assert start[:4] == ["WFOUR", "START", v, "E3fix-ceea59df"]
    assert start[6:] == ["264192" if v == "4" else "132096", "3", "8", "1"]
    assert len(start[4]) == 64 and int(start[4], 16) and start[4].encode() in body
    assert len(start[5]) == 8 and int(start[5], 16)
    assert done[:6] == ["WFOUR", "DONE", v, "1", "288", "8" if v == "4" else "16"] and len(done) == 7
    assert int(done[6], 16) & 13 == 1
    rows = []
    signatures = {}
    expected = [(t, (k+2*t) % 6, (j+t+z) & 1, (j+t) % 8)
                for t in range(3) for k in range(6) for j in range(8) for z in range(2)]
    boots = set()
    for record, key in zip(guest[1:-1], expected, strict=True):
        assert record[:2] == ["WFOUR", "R"] and len(record) == 20
        d = dict(zip(FIELDS, (int(v, 16 if i >= 14 else 10)
                              for i, v in enumerate(record[2:])), strict=True))
        assert tuple(d[k] for k in FIELDS[:4]) == key
        mode = d["mode"]
        if v in ("3","4"):
            d["variant"] = (d["trial"] + mode + d["id"]) % 3
        assert all(0 <= d[k] <= d["total"] for k in FIELDS[4:12])
        assert 0 < d["first"] < d["active"] <= d["ready"] < HZ
        assert d["total"] == d["ready"] + d["wait"] < HZ
        assert d["ready"] >= d["active"] + d["pack"] + d["setup"]
        assert (d["cpu"] == 0) == (mode == 0)
        assert d["length"] == (74304 if mode == 3 or (v != "1" and mode == 5) else 16512 if mode >= 2 else 0)
        if mode >= 2:
            boots.add(d["boot"])
            assert d["phase"] == 0x000f0305 and d["restore"] == d["boot"]
            if v != "1" and mode in (4, 5):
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
                  trials=len(rows), checked_i32=(1024 if v == "4" else 512)*len(rows), modes={})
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
    for a, variant in enumerate(variants):
        for f in (0, 1):
            for i, mode in enumerate(modes):
                group = [d for d in rows if d["mode"] == i and d["fast"] == f and d.get("variant", 0) == a]
                assert len(group) == 24 // len(variants)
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
