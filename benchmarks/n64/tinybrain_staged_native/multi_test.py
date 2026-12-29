"""Check the portable C chooser and both exported physical layouts."""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from codesign.tick_e2e import window_pack
from multi_compile import HALF, HERE, render


def test_layouts(report):
    objects, windows = report["objects"], report["windows"]
    sizes = {l: next(r["size"] for r in objects if r["id"] == f"l{l}s0")
             for l in range(12)}
    for key, exclusions, header in (
        ("layout", "exclusions", "multi_layout.inc"),
        ("alternative", "alternative_exclusions", "multi_layout_alt.inc"),
    ):
        layout = report[key]
        window_pack.validate(objects, windows, report[exclusions], layout)
        assert (HERE/header).read_text() == render(layout, sizes)
        conflict = {**layout, "l10s1": layout["l10s0"]}
        try:
            window_pack.validate(objects, windows, report[exclusions], conflict)
        except ValueError:
            pass
        else:
            raise AssertionError("overlapping expert slots accepted")


def test_c():
    source = r"""
#include <assert.h>
#include <string.h>
#include "multi_policy.inc"
#include LAYOUT

int main(void)
{
    unsigned prefill[24] = {[6]=7,[8]=7,[13]=7};
    const uint8_t empty[4] = {24,24,24,24};
    const uint8_t seed[4] = {6,8,13,24};
    const unsigned first[24] = {[19]=1,[20]=1,[6]=1,[7]=1};
    const unsigned changed[24] = {[8]=1,[13]=1,[20]=1,[19]=1};
    const unsigned weighted[24] = {[2]=2,[3]=3,[4]=7,[5]=1};
    const unsigned none[24] = {0};
    uint8_t out[4];

    assert(mr_quota[10] == 3 && mr_slot_bytes[10] == 784384);
    unsigned slots = 0;
    for (unsigned l=0; l<12; ++l) {
        slots += mr_quota[l];
        for (unsigned i=0; i<mr_quota[l]; ++i)
            assert(mr_slot_payload[l][i] && !(mr_slot_payload[l][i] % 2048));
    }
    assert(slots == 32);
    mr_choose(prefill, empty, out, 3);
    assert(!memcmp(out, seed, 3));
    mr_choose(first, out, out, 3);
    assert(out[0] == 6 && out[1] == 7 && out[2] == 19);
    mr_choose(prefill, empty, out, 3);
    assert(!memcmp(out, seed, 3));
    mr_choose(changed, out, out, 3);
    assert(out[0] == 19 && out[1] == 8 && out[2] == 13);
    mr_choose(weighted, seed, out, 2);
    assert(out[0] == 4 && out[1] == 3);
    mr_choose(weighted, seed, out, 4);
    assert(out[0] == 4 && out[1] == 3 && out[2] == 2 && out[3] == 5);
    mr_choose(none, seed, out, 4);
    assert(!memcmp(out, seed, 4));
}
"""
    with TemporaryDirectory(prefix="multi-test-", dir=HERE) as scratch:
        exe = Path(scratch)/"chooser"
        for layout in ("multi_layout.inc", "multi_layout_alt.inc"):
            subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror",
                            "-I", str(HERE), f'-DLAYOUT="{layout}"',
                            "-x", "c", "-", "-o", str(exe)],
                           input=source, text=True, check=True)
            subprocess.run([exe], check=True)


def test_receipts(report):
    for name, plan in report["plans"].items():
        leases = {r["id"]: r for r in plan["reservations"]}
        witness = plan["witness"]
        assert len(plan["transfers"]) == 112
        assert len(plan["next_carry"]) == 84
        for t in plan["transfers"]:
            ram = leases[t["ram"]]
            release = ram["release"]
            assert all(c in plan["prerequisites"][release] and
                       witness[c]["end"] <= witness[release]["start"]
                       for c in t["consumers"])
        for slot in plan["slots"]:
            lo, hi = slot["guarded_range"]
            ids = slot["carried_leases"]
            assert len(ids) == 28
            footprint = sorted(leases[id]["range"] for id in ids)
            assert footprint[0][0] == lo+4 and footprint[-1][1] == hi-4
            assert sum(b-a for a,b in footprint) == HALF
            assert all(b == c for (_,b),(c,_) in zip(footprint,footprint[1:]))
            edge = slot["replacement"]
            if edge:
                assert len(edge["release_ids"]) == 28
                assert max(witness[id]["end"] for id in edge["release_ids"]) < min(
                    witness[leases[id]["acquire"]]["start"] for id in ids), name


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--producer-evidence", type=Path, default=HERE/"multi_actions.json",
                        help="multi_actions.json from multi_compile.py --out")
    report = json.loads(parser.parse_args().producer_evidence.read_text())
    test_layouts(report)
    test_c()
    test_receipts(report)
    print("PASS: two layouts, rejected overlap, live C chooser, three 112-band receipts")

# Author · packed-executor · Codex GPT-6.2 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
