"""Verify the offline receipt, including all observed physical cuts."""
from collections import defaultdict
from pathlib import Path
import sys

PAGE = 131072
ARMS = "nz/wz/hz/hr/wr/nr/nr/wr/hr/hz/wz/nz".split("/")


def elapsed(end, start):
    return (end - start) & 0xffffffff


def cuts(fmt, band, row=128):
    if row < 128:
        index = (band - 10) * 128 + row
        return [(band, row, 0x215260 + index*128, 7421680 + index*128, 128)]
    index = band - 10
    size = 49664 if fmt == "h" else 66048
    source = 0xaa660 + "nwh".index(fmt) * 0x80000 + index * size
    dest = (7247600 if fmt == "h" else 6962928) + index * size
    left = min(size, PAGE - source % PAGE)
    output = [(band, 128, source, dest, left)]
    if left < size:
        output.append((band, 128, source+left, dest+left, size-left))
    return output


def check(path):
    rows = defaultdict(list)
    lengths = []
    for line in path.read_text().splitlines():
        if not line.startswith("H6W,"):
            continue
        lengths.append(len(line))
        _, key, *fields = line.split(",")
        rows[key].append(dict(field.split("=", 1) for field in fields))
    assert not rows["FAIL"]
    assert rows["BOOT"] == [dict(build="h6win28", memory="8388608", schema="1", cases="12")]
    assert rows["PLAN"][0]["arms"].split("/") == ARMS
    assert rows["END"] == [dict(mode="fallback", cases="12", errors="0", restored="1")]
    assert len(rows["CASE"]) == len(rows["CHECK"]) == len(rows["PROFILE"]) == 12
    assert len(rows["BAND"]) == 36
    assert rows["MAP"][0]["ring"] == "6962928"
    for i, arm in enumerate(ARMS):
        def by_case(key):
            return [r for r in rows[key] if int(r["id"]) == i]

        fmt, seed = arm
        refined = fmt == "h" and seed == "r"
        case, = by_case("CASE")
        profile, = by_case("PROFILE")
        oracle, = by_case("CHECK")
        assert (case["format"], case["seed"]) == (fmt, seed)
        assert profile["boot"] == profile["data"] == profile["after"]
        assert profile["restored"] == oracle["ok"] == "1"
        assert all(int(oracle[key]) == 0 for key in ("raw_bad","dot_bad","band_bad","guard_bad"))
        assert int(oracle["winner"]) == (1469 if seed == "r" else 1152)
        assert int(oracle["refined"]) == 2*refined
        start, end, total = (int(case[k]) for k in ("wall0","wall1","wall"))
        assert elapsed(end,start) == total and 0 < total < 0x80000000
        pieces = by_case("PI")
        expected = cuts(fmt,11) + cuts(fmt,12)
        if refined:
            expected += cuts(fmt,10,17) + cuts(fmt,11,61)
        assert len(pieces) == len(expected) == int(case["pieces"])
        last = 0
        for piece_id, (piece, expected_cut) in enumerate(zip(pieces,expected)):
            assert int(piece["piece"]) == piece_id
            assert tuple(int(piece[k]) for k in ("band","row","cart","dest","bytes")) == expected_cut
            assert int(piece["last"]) & 7 == 0
            lo, hi, idle = (elapsed(int(piece[k]),start) for k in ("len0","len1","idle"))
            assert last <= lo <= hi <= idle <= total
            if int(piece["busy_lo"]):
                assert hi <= elapsed(int(piece["busy_lo"]),start) <= idle
            last = idle
        bands = by_case("BAND")
        assert [b["band"] for b in bands] == ["9","10","11"]
        for band in bands:
            fold0, fold1 = (elapsed(int(band[k]),start) for k in ("fold0","fold1"))
            assert fold0 <= fold1 <= total
            assert int(band["refined"]) == (refined and band["band"] != "9")
            stamps = [int(band[k]) for k in ("submit","flush","joined","inv")]
            assert all(elapsed(hi,lo) < 0x80000000 for lo,hi in zip(stamps,stamps[1:]))
    assert max(lengths) < 240
    print(f"Ares fallback verified. {len(rows['PI'])} PI spans, 36 band rows, longest H6W row {max(lengths)} bytes")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
