"""V6LO and V6RT host registration and chronology checks."""
import unittest

from scripts.test_q8_capture import runner
import v6_logical_order_log as log


LO = "v6-logical-order"
RT = "v6-rank-transition"


def receipt(target, physical=True):
    rt = target == RT
    lines = []
    prefix = "V6RT" if rt else "V6LO"

    def emit(tag, **pairs):
        lines.append(",".join([prefix, tag] + [f"{k}={v}" for k, v in pairs.items()]))

    mode = "image_c" if physical else "fallback"
    off, on = (0x5b000000, 0x5b060000) if physical else (0, 0)
    boot, tuned = 0x03071240, 0x000f0028
    arms = "cxddxccxddxc" if rt else "ollolool"*4
    emit("IMAGE", mode=mode, boot=boot, tuned=tuned, fast_raw=off, trace_raw=0x08000000 if physical else 0, ok=1)
    emit("BOOT", build="v6rt28" if rt else "v6logical1", memory=8388608, schema=1, cases=len(arms))
    if rt:
        emit("PLAN", **log.RT_PLAN)
        emit("LAYOUT", **log.LAYOUT)
    else:
        emit("PLAN", **log.PLAN)
        emit("TRANSPORT", req=4, bytes=107520, bad=0, ok=1)
    for i, arm in enumerate(arms):
        def tick(t):
            return (i*3000-390+t) % 2**32

        emit("PROFILE", id=i, mode=mode, boot=boot, data=tuned if physical else boot,
             restored=boot, fast_on=on, fast_end=on, fast_off=off, window=2000, ok=1)
        if not rt:
            pi, cache = ("sc", "sw", "ac", "aw")[i//8]
            emit("CASE", id=i, arm=arm, pi=pi, cache=cache, depth=3320, order=228 if arm=="o" else 99, total=1800)
            emit("STAMP", id=i, start=tick(0), lookup_end=tick(35), exec_end=tick(1510),
                 upkeep_end=tick(1516), combine_end=tick(1797), end=tick(1800))
            emit("PART", id=i, dispatch=70, issue=232, join=539, wire_busy=48 if pi=="s" else 1, req=48, bytes=1290240)
            emit("CHECK", id=i, raw_bad=0, plane_bad=0, out_bad=0, guard_bad=0, pi_bad=0, ok=1)
            continue
        emit("CASE", id=i, arm=arm, first=int(i==0), order=180 if arm=="d" else 228)
        emit("STAMP", id=i, start=tick(0), select_end=tick(30), combine_start=tick(1680), end=tick(1800))
        for service, logical in enumerate((0, 1, 3, 2) if arm=="d" else range(4)):
            key = log.KEYS[logical]
            base = 100+400*service
            emit("RANK", id=i, service=service, logical=logical, key=key, bind=tick(base),
                 gate_start=tick(base+50), gate_end=tick(base+90), down_start=tick(base+95),
                 stage_start=tick(base+200), terminal_start=tick(base+270),
                 terminal_end=tick(base+300), end=tick(base+330))
            for kind, addr, size, issue, join in (
                ("g", log.GATES[logical], 28416, base-142 if service else base+20, base-90 if service else base+26),
                ("d", log.DOWNS[logical], 18944, base+210, base+218),
            ):
                clear = kind == "g" and service == 1
                emit("PI", id=i, service=service, kind=kind, key=key, cart=addr,
                     dram=log.LAYOUT["parity0" if kind=="g" else "parity1"], bytes=size,
                     issue=tick(issue), len_lo=tick(issue+2), len_hi=tick(issue+4),
                     join_lo=tick(join), join_hi=tick(join+10), first=8 if clear else 1, final=8,
                     polls=1 if clear else 3)
        emit("CHECK", id=i, raw_bad=0, plane_bad=0, gate_bad=0, mix_bad=0, pi_bad=0, guard_bad=0, ok=1)
    emit("END", mode=mode, cases=len(arms), errors=0, restored=1)
    return ("\n".join(lines)+"\n").encode()


class OrderChecks(unittest.TestCase):
    def test_pins_and_clocks(self):
        self.assertEqual(runner.IMAGES[LO], (1081344, "8e131d6138aff9ff317856e2a39b0388eb9f1c137405cb1e2c8ec24d05c91217"))
        self.assertEqual(runner.IMAGES[RT], (1212416, "2fe90e449b4d44dfdc54d39ddf932191dd35f87b52e348b9ba3af17d89fa88f1"))
        for target in (LO, RT):
            for physical in (False, True):
                wire = runner.Wire(None, None, target)
                wire.text.extend(receipt(target, physical))
                result = wire.result(target, 0)
                self.assertEqual(result["timing_usable"], physical)
                cases = result["cases"]
                self.assertEqual(cases[0]["total"], 1800)
                if target == LO:
                    self.assertEqual(cases[0]["exec_other"], 634)
                    self.assertEqual(cases[31]["excluding_pi"], 1029)
                else:
                    self.assertEqual(cases[0]["ranks"][1]["gate_pi"]["issue_to_idle"], 62)
                    self.assertEqual([r["key"] for r in cases[2]["ranks"]], [4, 18, 11, 17])

    def rejected(self, target, changes):
        raw = receipt(target)
        for src, dst in changes:
            self.assertIn(src, raw)
            with self.subTest(src=src), self.assertRaises(ValueError):
                runner.logs.verify(target, raw.replace(src, dst, 1))
        for bad in (raw+raw, raw[:-1], raw.replace(b"plane_bad=0", b"plane_bad=1", 1)):
            with self.assertRaises(ValueError):
                runner.logs.verify(target, bad)

    def test_lo_rejects(self):
        self.rejected(LO, [(b"pi=a,cache=w", b"pi=a,cache=c"), (b"order=99", b"order=228"),
                           (b"bytes=107520", b"bytes=107519"), (b"join=539", b"join=1500"),
                           (b"total=1800", b"total=1799"), (b"wire_busy=48", b"wire_busy=49"),
                           (b"req=48,bytes=1290240", b"req=47,bytes=1290240")])

    def test_rt_rejects(self):
        self.rejected(RT, [(b"order=180", b"order=228"), (b"first=1,order", b"first=0,order"),
                           (b"logical=3,key=11", b"logical=2,key=11"), (b"bytes=28416", b"bytes=18944"),
                           (b"kind=g,key=18", b"kind=d,key=18"), (b"join_lo=20,", b"join_lo=5,"),
                           (b"issue=4294967264", b"issue=4294967277"), (b"window=2000", b"window=1760"),
                           (b"first=8,final=8,polls=1", b"first=1,final=8,polls=1"),
                           (b"final=8,polls=3", b"final=9,polls=3"), (b"mix_bad=0", b"mix_bad=1")])


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.154
