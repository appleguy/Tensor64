"""Exercise the autonomous QK sweep and the single raw lease in V6QC."""
import unittest

from scripts.test_v6_qkv_layer import receipt as layer_receipt, runner, layer
from scripts.test_v6_paired_runs import packet


TARGET = "v6-qkv-concurrent"
ARMS = "rccrcrrcrc"
SEGMENTS = (0, 2, 3, 4, 8, 9, 10, 11, 12, 15, 16, 17, 19, 21, 22, 23)


def receipt(physical=True, origin=0):
    lines, emit = packet("V6QC")
    workers, worker = packet("V6QC")

    def tick(t):
        return (origin+t) % 2**32

    for line in layer_receipt(physical, True, origin).decode().splitlines():
        _, tag, *values = line.split(",")
        row = dict(field.split("=") for field in values)
        i = int(row.get("id", -1))
        if tag == "BOOT":
            row.update(build="v6qc28")
        if tag == "PLAN":
            row.update(arms=ARMS)
        if tag == "PREFLIGHT":
            emit("UCODE", lo=tick(150), hi=tick(410), bytes=1376)
        if tag == "PRE":
            row.update(v_lines=512)
        if tag == "CASE":
            row.update(arm=ARMS[i], weight_lines=0, o_lines=96)
        if i == 9 and tag == "QK":
            b = int(row["band"])
            seg = SEGMENTS[b]
            disjoint = seg in (0, 12, 17)
            t = 451900+1000*(seg+1)+(120 if disjoint else -200)
            row.update(lo=tick(t), hi=tick(t+60))
            worker("ASYNC", id=i, band=b, seg=seg, head_groups=8 if disjoint else 2,
                   start=tick(t), kick=tick(t+10), work_lo=tick(t+20), work_hi=tick(t+30),
                   join=tick(t+40), done=tick(t+50), reduce_end=tick(t+60), status=4 if b%2 else 3)
        if i == 9 and tag == "V" and row["band"] in ("16", "18"):
            row.update(lo=tick(453040 if row["band"] == "16" else 465040))
        if i == 9 and tag == "CHECK":
            lines.extend(workers)
        emit(tag, **row)
    return ("\n".join(lines)+"\n").encode()


class Concurrent(unittest.TestCase):
    def test_registration_and_wrap(self):
        self.assertEqual(runner.IMAGES[TARGET], (8175616, "5016466593cf627eb634e4aab79209216916d4d250d62c39416e69cdc508c0aa"))
        for physical in (True, False):
            for origin in (0, -200, -453045, -454741):
                wire = runner.Wire(None, None, TARGET)
                wire.text.extend(receipt(physical, origin))
                result = wire.result(TARGET, 0)
                self.assertEqual(result["timing_usable"], physical)
                self.assertEqual(result["ucode"]["total"], 260)
                self.assertEqual([len(c["async_rows"]) for c in result["cases"]], [0]*9+[16])
                for d in result["cases"][9]["async_rows"]:
                    self.assertEqual([d[k] for k in ("submit", "work", "wait", "reduce")], [10]*4)
        wire = runner.Wire(None, None, TARGET)
        wire.text.extend(b"V6QC,FAIL,reason=raw_pending\n")
        with self.assertRaisesRegex(ValueError, "unsuccessful guest terminal"):
            wire.result(TARGET, 0)

    def test_reject_early_reuse_wrong_publication_or_window(self):
        raw = receipt().decode()
        for src, dst in (("hi=410,bytes=1376", "hi=410,bytes=1368"), ("lo=150,hi=410", "lo=120,hi=410"),
                         ("seg=0,head_groups=8", "seg=0,head_groups=2"), ("seg=2,head_groups=2", "seg=1,head_groups=2"),
                         ("ASYNC,id=9,band=4", "ASYNC,id=9,band=3"), ("work_lo=453040", "work_lo=453041"),
                         ("join=453060", "join=453049"), ("reduce_end=453080", "reduce_end=453081"),
                         ("V,id=9,band=16,lo=453040", "V,id=9,band=16,lo=453041"),
                         ("open=454900", "open=454750"), ("len=453000", "len=453025"),
                         ("clear=454500", "clear=454701"), ("dmem_bad=0", "dmem_bad=1"),
                         ("V6QC,END", "V6QL,END"), ("v_lines=512", "v_lines=3264")):
            self.assertIn(src, raw)
            with self.subTest(src=src), self.assertRaises(ValueError):
                layer.verify(raw.replace(src, dst, 1).splitlines(), concurrent=True)
        for work in (10, 1600):
            line = next(t for t in raw.splitlines() if t.startswith("V6QC,V,id=9,band=16,"))
            with self.assertRaises(ValueError):
                layer.verify(raw.replace(line, line.replace("work=1200", f"work={work}")).splitlines(), concurrent=True)


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.254
