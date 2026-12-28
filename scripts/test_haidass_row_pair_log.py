"""Exercise HRP warmup, paired packing, Count wrap and run-only timing."""
import unittest

from scripts.test_q8_capture import runner, run_q8_mac
import haidass_row_pair_log as hrp


TARGET = "haidass-row-pair"


def receipt(physical=True):
    lines = []

    def emit(tag, **fields):
        lines.append(f"HRP,{tag}," + ",".join(f"{k}={v}" for k, v in fields.items()))

    mode = "image_c" if physical else "fallback"
    off, on = (0x5b000000, 0x5b060000) if physical else (0, 0)
    boot, tuned = 0x03071240, 0x000f0028
    emit("IMAGE", mode=mode, boot=boot, tuned=tuned, fast_raw=off, trace_raw=0x08000000 if physical else 0, ok=1)
    emit("BOOT", build="hrp28r1", memory=8388608, schema=1, cases=14)
    emit("PLAN", **hrp.PLAN)
    for i, arm in enumerate("cdcddccddccddc"):
        emit("PROFILE", id=i, mode=mode, boot=boot, data=tuned if physical else boot,
             restored=boot, fast_on=on, fast_end=on, fast_off=off, window=1600, ok=1)
        kinds, starts, pack = ("rr", (500, 950), 420) if arm == "c" else ("pr", (20, 500), 460)
        last = starts[1]+400

        # Wrap on the first run and exercise an immediate halt on pack.
        def tick(t):
            return (12000*i-750+t) % 2**32

        emit("CASE", id=i, arm=arm, warmup=int(i < 2), pack0=tick(0), pack1=tick(pack), first=tick(500),
             last=tick(last), commands=kinds.count("r"), charged=last, wall=last-500)
        for j, (kind, t) in enumerate(zip(kinds, starts)):
            emit("CMD", id=i, i=j, kind=kind, imem=hrp.IMEM[arm, kind], setup0=tick(t), setup1=tick(t+90),
                 sp0=tick(t+110), issued=tick(t+150), sp_prev=tick(t+(150 if kind == "p" else 320)),
                 sp1=tick(t+360), end=tick(t+400), before=1 if not i and not j else 3,
                 after=3, pi0=8, pi1=8)
        emit("CHECK", id=i, words=1792, carrier_bad=0, panel_bad=0, act_bad=0, out_bad=0,
             guard_bad=0, imem_bad=0, ok=1)
    emit("END", mode=mode, cases=14, errors=0, restored=1)
    return ("\n".join(lines)+"\n").encode()


class RowPair(unittest.TestCase):
    def test_wire(self):
        self.assertEqual(runner.IMAGES[TARGET], (278528, "290e40526ac6025584bae260190922561c635fd12b79cdd994eb7ba2186cfc96"))
        modules = list(run_q8_mac.SOURCES)
        self.assertLess(modules.index("haidass_row_pair_log"), modules.index("q8_capture_log"))
        for physical in (True, False):
            wire = runner.Wire(None, None, TARGET)
            wire.text.extend(receipt(physical))
            result = wire.result(TARGET, 0)
            self.assertEqual(result["timing_usable"], physical)
            self.assertEqual(result["warmup_ids"], [0, 1])
            self.assertEqual(result["measured_ids"], list(range(2, 14)))
            cases = result["cases"]
            self.assertLess(cases[0]["last"], cases[0]["pack0"])
            for c in cases:
                paired = c["arm"] == "d"
                self.assertEqual(c["charged"], c["reformat"]+c["prelaunch"]+c["wall"])
                self.assertEqual(c["wall"], 400 if paired else 850)
                self.assertEqual(c["commands"], 1 if paired else 2)
                self.assertEqual("".join(x["kind"] for x in c["cmds"]), "pr" if paired else "rr")
                for x in c["cmds"]:
                    self.assertEqual((x["wall"], x["setup"], x["submit"], x["wait"]), (400, 90, 40, 210))
                    self.assertEqual(x["poll_width"], 210 if x["kind"] == "p" else 40)
                    self.assertEqual(x["total"], x["submit"]+x["wait"])

    def test_rejections(self):
        raw = receipt()
        for src, dst in ((b"hrp28r1", b"hpn28r1"), (b"cdcddcc", b"cdcdcdc"),
                         (b"rows=8", b"rows=4"), (b"bytes=57792", b"bytes=49536"),
                         (b"pitch=26880", b"pitch=0"), (b"warmup=1", b"warmup=0"),
                         (b"window=1600", b"window=1350"), (b"commands=1", b"commands=2"),
                         (b"charged=1350", b"charged=850"), (b"wall=400", b"wall=900"),
                         (b"pack1=11710", b"pack1=11669"), (b"pack1=11710", b"pack1=11751"),
                         (b"kind=p", b"kind=r"), (b"i=1,kind=r", b"i=0,kind=r"),
                         (b"imem=", b"imem=9"), (b"setup0=200,", b"setup0=150,"),
                         (b"sp_prev=70,", b"sp_prev=110,"), (b"sp1=110,", b"sp1=150,"),
                         (b"pi0=8", b"pi0=9"), (b"pi1=8", b"pi1=12"),
                         (b"before=1", b"before=5"), (b"after=3", b"after=1"),
                         (b"words=1792", b"words=896"), (b"panel_bad=0", b"panel_bad=1"),
                         (b"act_bad=0", b"act_bad=1"), (b"out_bad=0", b"out_bad=1"),
                         (b"guard_bad=0", b"guard_bad=1"), (b"imem_bad=0", b"imem_bad=1"),
                         (b"restored=1\n", b"restored=0\n")):
            self.assertIn(src, raw)
            with self.subTest(src=src), self.assertRaises(ValueError):
                runner.logs.verify(TARGET, raw.replace(src, dst, 1))
        for value in (raw+raw, raw[:-1], raw.replace(b"HRP,CMD", b"HQR,CMD", 1)):
            with self.assertRaises(ValueError):
                runner.logs.verify(TARGET, value)
        wire = runner.Wire(None, None, TARGET)
        wire.text.extend(b"HRP,FAIL,reason=setup\n")
        with self.assertRaisesRegex(ValueError, "unsuccessful guest terminal"):
            wire.result(TARGET, 0)


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.116
