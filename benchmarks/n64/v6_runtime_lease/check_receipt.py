"""Check the linked placement receipt and emit only offline evidence metrics."""
import argparse
import json
from pathlib import Path


def check(lines):
    rows = []
    for line in lines:
        if not line.startswith("V6L,"):
            continue
        _, tag, *fields = line.strip().split(",")
        assert tag != "FAIL", line
        rows.append((tag, dict(field.split("=", 1) for field in fields)))
    assert [tag for tag, _ in rows] == ["BOOT"] + [
        "WORK", "SP", "SP", "PI", "SP", "PI"
    ] * 2 + ["END"]
    boot = {k: int(v, 0) for k, v in rows[0][1].items()}
    assert 0x2A2228 <= boot["break"] <= boot["heap"] < boot["cap"] == 0x600000
    assert boot["frame_bytes"] == 307200 and boot["vi"] in (boot["vi0"], boot["vi1"])
    low, high = sorted((boot["vi0"], boot["vi1"]))
    assert boot["break"] <= low and low+307200 <= high and high+307200 <= boot["heap"]
    raw, logits = 0, 0
    breaks = {}
    for i, (prompt_rows, size) in enumerate(((32, 1237760), (43, 1533632))):
        work, gate, head0, pi0, head1, pi1 = [fields for _, fields in rows[1+6*i:7+6*i]]
        w = {k: int(v, 0) for k, v in work.items()}
        assert (w["rows"], w["bytes"], w["enomem"]) == (prompt_rows, size, 1)
        assert w["end"]-w["start"] == size and w["start"] % 64 == 0
        assert high+307200 <= w["start"] < w["end"] <= w["brk"] <= boot["cap"]
        assert 0x7F0000 <= w["stack"] < 0x800000
        breaks[prompt_rows] = w["brk"]
        for sp, shape, nraw, nlogits in (
            (gate, "gate4", 384, 64), (head0, "head6", 312, 104), (head1, "head6", 312, 104)
        ):
            assert sp["shape"] == shape and int(sp["status"], 0) & 0xF == 3
            assert sp["dmem_bad"] == sp["output_bad"] == "0"
            assert (int(sp["raw"]), int(sp["logits"])) == (nraw, nlogits)
            raw += nraw
            logits += nlogits
        for parity, pi in enumerate((pi0, pi1)):
            p = {k: int(v, 0) for k, v in pi.items()}
            assert (p["rows"], p["parity"], p["target"], p["bytes"], p["guard_bad"]) == (
                prompt_rows, parity, 0x600040+parity*0x20000, 65520, 0
            )
    end = {k: int(v, 0) for k, v in rows[-1][1].items()}
    assert end["cases"] == 2 and end["errors"] == 0
    assert max(breaks.values()) <= end["peak"] <= boot["cap"]
    assert 0x7F0000 <= end["stack_sample"] < 0x800000
    return dict(cases=2, pi_verified_bytes=4*65520, integer_lanes=raw, logits=logits,
                linked_break=boot["break"], boot_break=boot["heap"], break_rows32=breaks[32],
                break_rows43=breaks[43], peak_break=end["peak"], cap=boot["cap"],
                headroom=boot["cap"]-end["peak"], lowest_sampled_stack=end["stack_sample"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.receipt.read_text().splitlines()), sort_keys=True))
