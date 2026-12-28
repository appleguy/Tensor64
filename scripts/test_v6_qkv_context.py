"""V6QX sweep order, guarded KV placement, case ownership and diagnostic coverage."""
from contextlib import redirect_stderr
from io import StringIO
import sys
import unittest
from unittest.mock import patch

from scripts.test_v6_qkv_layer import receipt as layer_receipt, runner, run_q8_mac
from scripts.test_v6_paired_runs import packet
import v6_qkv_context_log as context


TARGET = "v6-qkv-context"
FORWARD = "t4 t16 t32 t34 c34 t48 t64 t65 t96 t127 t128".split()
ORDER = (FORWARD + FORWARD[::-1])*2 + ["t34", "t65"]


def receipt(physical=True, origin=0):
    """Reuse the reduced lean and diagnostic schedules from the V6QL synthetic data."""
    lines, emit = packet("V6QX")
    source = layer_receipt(physical, True, origin).decode().splitlines()
    lines.append(source[0].replace("V6QL,", "V6QX,"))
    emit("BOOT", build="v6qx28", memory=8388608, schema=1, cases=46)
    emit("PLAN", layer=3, lives="4/16/32/34/48/64/65/96/127/128", passes=4, diag_first=44,
         low="0x15d3e0", high="0x0b9420", qkv_lens=24, qkv_bytes=611328, o_lens=13, o_bytes=312576)
    lines.append(source[3].replace("V6QL,", "V6QX,") + ",heap=0x000b93e0,vi=0x000a53e0,frame=81920")
    lines.append(source[4].replace("V6QL,", "V6QX,"))
    for i, name in enumerate(ORDER):
        donor = 9 if i >= 44 else 1
        group = layer_receipt(physical, True, origin+(i-donor)*50000).decode().splitlines()
        for line in group:
            if f",id={donor}," not in line:
                continue
            _, tag, *values = line.split(",")
            row = dict(pair.split("=") for pair in values)
            row.update(id=i)
            if tag == "CASE":
                row.update(live=name[1:], reader=name[0])
            if tag == "PRE":
                row.update(seed=int(i >= 22))
            emit(tag, **row)
    lines.append(source[-1].replace("V6QL,", "V6QX,").replace("cases=10", "cases=46"))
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
        for fixture, message in ((TARGET, "expected the authorized SC64 serial"),
                                 ("v6-qkv-layer", "deadline above 300 seconds")):
            err = StringIO()
            with patch.dict(sys.modules, sc64_live=None, sc64_lock=None), redirect_stderr(err), self.assertRaises(SystemExit):
                runner.main(["capture", fixture, "--timeout", "480", "--serial", "invalid", "--rom", "-", "--out", "-"])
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


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.257
