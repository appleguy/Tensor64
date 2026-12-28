"""V6QX and V6QD sweep order, guarded KV placement and off-clock controls."""
from contextlib import redirect_stderr
from io import StringIO
import sys
import unittest
from unittest.mock import patch

from scripts.test_v6_qkv_layer import receipt as layer_receipt, runner, run_q8_mac
from scripts.test_v6_paired_runs import packet
import v6_qkv_context_log as context


TARGET = "v6-qkv-context"
DISTRIBUTION = "v6-qkv-distribution"
FORWARD = "t4 t16 t32 t34 c34 t48 t64 t65 t96 t127 t128".split()
ORDER = (FORWARD + FORWARD[::-1])*2 + ["t34", "t65"]
PAIRS = [d+str(n) for n in (4, 16, 32, 34, 48, 64, 65, 96, 127, 128) for d in "qr"]
PAIRED_ORDER = (PAIRS + PAIRS[::-1])*2 + ["q34", "r34", "q65", "r65"]


def receipt(physical=True, origin=0, *, distribution=False):
    """Reuse the reduced lean and diagnostic schedules from the V6QL synthetic data."""
    prefix, build, order, first = (("V6QD", "v6qd28", PAIRED_ORDER, 80) if distribution
                                   else ("V6QX", "v6qx28", ORDER, 44))
    lines, emit = packet(prefix)
    source = layer_receipt(physical, True, origin).decode().splitlines()
    lines.append(source[0].replace("V6QL,", prefix+","))
    emit("BOOT", build=build, memory=8388608, schema=1, cases=len(order))
    emit("PLAN", layer=3, lives="4/16/32/34/48/64/65/96/127/128", passes=4, diag_first=first,
         low="0x15d3e0", high="0x0b9420", qkv_lens=24, qkv_bytes=611328, o_lens=13, o_bytes=312576)
    lines.append(source[3].replace("V6QL,", prefix+",") + ",heap=0x000b93e0,vi=0x000a53e0,frame=81920")
    lines.append(source[4].replace("V6QL,", prefix+","))
    for i, name in enumerate(order):
        donor = 9 if i >= first else 1
        group = layer_receipt(physical, True, origin+(i-donor)*50000).decode().splitlines()
        for line in group:
            if f",id={donor}," not in line:
                continue
            _, tag, *values = line.split(",")
            row = dict(pair.split("=") for pair in values)
            row.update(id=i)
            if tag == "CASE":
                row.update(live=name[1:], reader="t" if distribution else name[0])
                if distribution:
                    row.update(dist=name[0])
            if tag == "PRE":
                row.update(seed=int(i >= first//2))
            if distribution and tag == "CHECK":
                skip, far, wide = context.CENSUS[name[0]][int(name[1:])]
                emit("BRANCH", id=i, terms=12*int(name[1:]), skip=skip, zero=12, far=far, wide=wide)
            emit(tag, **row)
    lines.append(source[-1].replace("V6QL,", prefix+",").replace("cases=10", f"cases={len(order)}"))
    return ("\n".join(lines)+"\n").encode()


class Context(unittest.TestCase):
    def test_wire_and_deadline_scope(self):
        self.assertEqual(runner.IMAGES[TARGET], (8175616, "60379945eb0889a4f809ea80d9b7544f8721de4227814cd41d20474fd4d14823"))
        sources = list(run_q8_mac.SOURCES)
        self.assertLess(sources.index("v6_qkv_layer_log"), sources.index("v6_qkv_context_log"))
        self.assertLess(sources.index("v6_qkv_context_log"), sources.index("q8_capture_log"))
        wire = runner.Wire(None, None, TARGET)
        wire.text.extend(receipt(False))
        self.assertEqual(wire.result(TARGET, 0)["terminal"], context.FALLBACK)
        # Stop at argument validation. An invalid serial and absent drivers
        # keep this test offline even when the deadline is accepted.
        for fixture, timeout, message in ((TARGET, 480, "expected the authorized SC64 serial"),
                                          (DISTRIBUTION, 600, "expected the authorized SC64 serial"),
                                          (TARGET, 481, "deadline above 480 seconds"),
                                          ("sd-rank-watch", 481, "deadline above 480 seconds"),
                                          ("pi-scatter", 481, "deadline above 480 seconds"),
                                          ("v6-qkv-layer", 480, "deadline above 300 seconds")):
            err = StringIO()
            with patch.dict(sys.modules, sc64_live=None, sc64_lock=None), redirect_stderr(err), self.assertRaises(SystemExit):
                runner.main(["capture", fixture, "--timeout", str(timeout), "--serial", "invalid", "--rom", "-", "--out", "-"])
            self.assertIn(message, err.getvalue())

    def test_checked_sweep(self):
        for physical, origin in ((True, -2199975), (False, -2251910)):
            r = context.verify(receipt(physical, origin).decode().splitlines())
            self.assertEqual(r["timing_usable"], physical)
            self.assertEqual(r["measured_ids"], list(range(44)))
            self.assertEqual(r["diagnostic_ids"], [44, 45])
            self.assertEqual(r["lease"]["frame"], 81920)
            self.assertEqual([x["reader"]+str(x["live"]) for x in r["cases"]], ORDER)
            self.assertEqual([len(x["pi"]) for x in r["cases"]], [0]*44+[37, 37])
            self.assertEqual([x["total"] for x in r["cases"]], [44000]*46)

    def test_context_damage(self):
        raw = receipt().decode()
        for src, dst in (("heap=0x000b93e0", "heap=0x000b93e1"), ("vi=0x000a53e0", "vi=0x000a53e1"),
                         ("frame=81920", "frame=0"), ("high=0x0b9420", "high=0x15d3e0"),
                         ("live=34,reader=c", "live=34,reader=t"), ("live=65,reader=t", "live=64,reader=t"),
                         ("id=21,seed=0", "id=21,seed=1"), ("id=22,seed=1", "id=22,seed=0"),
                         ("id=44,arm=r,diag=1", "id=44,arm=r,diag=0"), ("PI,id=45,seq=36", "PI,id=45,seq=35"),
                         ("kv_bad=0,attn_bad=0", "kv_bad=1,attn_bad=0"), ("V6QX,END", "V6QL,END")):
            self.assertIn(src, raw)
            with self.subTest(src=src), self.assertRaises(ValueError):
                context.verify(raw.replace(src, dst, 1).splitlines())


class Distribution(unittest.TestCase):
    def test_wire_registration(self):
        self.assertEqual(runner.IMAGES[DISTRIBUTION], (8175616, "379bd71bf3981a7b7093b2f7bd8aedea864ed04863ed80fffe017aebfe82d84d"))
        for physical in (False, True):
            wire = runner.Wire(None, None, DISTRIBUTION)
            wire.text.extend(receipt(physical, distribution=True))
            result = wire.result(DISTRIBUTION, 0)
            self.assertEqual(result["timing_usable"], physical)
        wire = runner.Wire(None, None, DISTRIBUTION)
        wire.text.extend(b"V6QD,FAIL,reason=oracle\n")
        with self.assertRaisesRegex(ValueError, "unsuccessful guest terminal"):
            wire.result(DISTRIBUTION, 0)

    def test_sweep_and_clock_wrap(self):
        for physical, origin in ((True, -4001950), (False, -4152000)):
            r = context.verify(receipt(physical, origin, distribution=True).decode().splitlines(), distribution=True)
            self.assertEqual(r["timing_usable"], physical)
            self.assertEqual(r["measured_ids"], list(range(80)))
            self.assertEqual(r["diagnostic_ids"], [80, 81, 82, 83])
            self.assertEqual([x["dist"]+str(x["live"]) for x in r["cases"]], PAIRED_ORDER)
            self.assertEqual([len(x["pi"]) for x in r["cases"]], [0]*80+[37]*4)
            self.assertEqual([x["branch"]["id"] for x in r["cases"]], list(range(84)))
            self.assertEqual([r["cases"][i]["branch"]["skip"] for i in (18, 19, 20, 21)], [894, 0, 0, 894])
            self.assertEqual([r["cases"][i]["branch"]["wide"] for i in (80, 81, 82, 83)], [159, 363, 311, 745])

    def test_census_and_identity(self):
        raw = receipt(distribution=True).decode()
        for src, dst in (("BRANCH,id=0", "BRANCH,id=1"), ("terms=48", "terms=49"),
                         ("skip=0,", "skip=1,"), ("skip=26,", "skip=0,"),
                         ("zero=12", "zero=11"), ("wide=8", "wide=11"), ("wide=8", "wide=7"),
                         ("far=29", "far=28"), ("live=34,reader=t,dist=q", "live=34,reader=c,dist=q"),
                         ("id=39,seed=0", "id=39,seed=1"), ("id=40,seed=1", "id=40,seed=0"),
                         ("id=80,arm=r,diag=1", "id=80,arm=r,diag=0"),
                         ("PI,id=83,seq=36", "PI,id=83,seq=35"), ("V6QD,END", "V6QX,END")):
            self.assertIn(src, raw)
            with self.subTest(src=src), self.assertRaises(ValueError):
                context.verify(raw.replace(src, dst, 1).splitlines(), distribution=True)


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.257
# V6QD · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.276
