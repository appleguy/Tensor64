"""Run with the December unified-planner on PYTHONPATH and the v6 link inputs."""
from pathlib import Path
import unittest

from codesign.tick_e2e.legacy_replay import resident_inputs, replay


def compare(checker, timed, link, lane):
    import horizon_v6 as hv
    nm = hv.pv.link(link)
    for price in (0, 64):
        stages = hv.attention_stages(timed, lane, nm, offsets=(1792,), dirty=20)
        stages = tuple(hv.replace(s, precision=hv.replace(s.precision,
                       prices={**s.precision.prices, "PI_SP_conflict": price})) for s in stages)
        result = hv.select_horizon(stages)
        g = stages[0].precision.geometry
        args = (result, g.base, g.banks*g.bank_bytes)
        report = replay(checker, *args)
        print(price, report)
        case = unittest.TestCase()
        case.assertEqual(report["transfers"], 16)
        # project_matrix drains on exit. K shares Q's prepared inputs but
        # cannot reuse its loaded RSP image or its constants after the drain.
        for stage, (wave, schedule, detail) in zip(stages, result.waves, strict=True):
            transfers = stage.precision.trace(wave, schedule, detail)
            uploads = [(a.address, a.size) for a in transfers
                       if a.op == "SP" and a.size in (512, 16)]
            case.assertEqual(uploads, [(nm["code"][0], 512), (nm["q4_constants"][0], 16)])
        z, plan = resident_inputs(*args)
        def reject(refusal, data):
            with case.assertRaisesRegex(AssertionError, refusal):
                checker.check(z, {**plan, **data})
        addresses = plan["addr"]
        reject("outside RAM", dict(addr=[z["cap"], *addresses[1:]]))
        reject("unaligned", dict(addr=[addresses[0]+1, *addresses[1:]]))
        a, _, _ = plan["loads"][0]
        reject("load index", dict(loads=[(a, -1, 0), *plan["loads"][1:]]))
        reject("never loaded", dict(loads=plan["loads"][1:]))
        if price == 0:
            reject("address clash", dict(addr=[addresses[0], addresses[0], *addresses[2:]]))
            # Disjoint byte intervals sharing the last cache line.
            edge = addresses[0]+z["blocks"][0]["bytes"]+8
            blocks = [dict(z["blocks"][0], bytes=z["blocks"][0]["bytes"]+8), *z["blocks"][1:]]
            with case.assertRaisesRegex(AssertionError, "cache-line ownership clash"):
                checker.check(dict(z, blocks=blocks), dict(plan, addr=[addresses[0],edge,*addresses[2:]]))


if __name__ == "__main__":
    import sys
    import check
    compare(check, *map(Path, sys.argv[1:]))
