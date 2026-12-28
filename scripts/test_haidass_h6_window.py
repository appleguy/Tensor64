"""Exercise H6W decoder geometry and causal checks without hardware."""
import unittest

from scripts.test_v6_paired_runs import packet
import haidass_h6_window_log as h6


def receipt(physical=True, origin=0):
    lines, emit = packet("H6W")
    mode = "image_c" if physical else "fallback"
    boot, tuned = 0x03071240, 0x000f0028
    on, off = (0x5b06001a, 0x5b00002b) if physical else (0, 0)
    emit("IMAGE", mode=mode, boot=boot, tuned=tuned, fast_raw=off, trace_raw=0x08000000 if physical else 0, ok=1)
    emit("BOOT", build="h6win28", memory=8388608, schema=1, cases=12)
    emit("MAP", heap=507840, end=7782336, vi=288448, ring=6962928, ring_end=7487216,
         raw0=7536640, raw1=7544832, act=7557120)
    arms = "nz/wz/hz/hr/wr/nr/nr/wr/hr/hz/wz/nz"
    emit("PLAN", arms=arms, rows=128, k=512, held="9/10", terminal=12, native=66048, high=49664, low=128)
    for i, (fmt, seed) in enumerate(arms.split("/")):
        def tick(n):
            return (origin + i*3000 + n) % 2**32

        low = fmt == "h" and seed == "r"
        emit("PROFILE", id=i, boot=boot, data=tuned if physical else boot, after=boot,
             on=on, end=on, off=off, restored=1)
        emit("CASE", id=i, format=fmt, seed=seed, wall0=tick(0), wall1=tick(1300), wall=1300, pieces=5 if low else 3)
        size, dest, left = (49664, 7297264, 38816) if fmt == "h" else (66048, 7028976, 22432)
        base = {"n": 764000, "w": 1288288, "h": 1796192}[fmt]
        pieces = [
            (11, 128, base, dest, left, 10, 25, 130, 220),
            (11, 128, base+left, dest+left, size-left, 230, 240, 280, 450),
            (12, 128, base+size, dest+size, size, 500, 520, None, 700 if low else 1240),
        ]
        if low:
            pieces.extend(((10, 17, 2185952, 7423856, 128, 720, 730, 760, 810),
                           (11, 61, 2207968, 7445872, 128, 1050, 1060, None, 1150)))
        for j, (band, row, cart, dest, length, lo, hi, busy, idle) in enumerate(pieces):
            emit("PI", id=i, piece=j, band=band, row=row, cart=cart, dest=dest, bytes=length,
                 len0=tick(lo), len1=tick(hi), busy_lo=tick(busy) if busy is not None else 0,
                 idle=tick(idle), first=1 if busy is not None else 8, last=8)
        for band, submit, flush, joined, inv, lo, hi in (
                (9, -400, -350, -200, -150, 100, 270),
                (10, 40, 80, 300, 330, 600, 900),
                (11, 555, 580, 945, 960, 970, 1200)):
            emit("BAND", id=i, band=band, submit=tick(submit), flush=tick(flush), joined=tick(joined),
                 inv=tick(inv), fold0=tick(lo), fold1=tick(hi), refined=int(low and band != 9))
        winner, score = (1152, "0x46ce2ef0") if seed == "z" else (1469, "0x468b9a72")
        emit("CHECK", id=i, refined=2*low, raw_bad=0, dot_bad=0, band_bad=0,
             guard_bad=0, winner=winner, score=score, ok=1)
    emit("END", mode=mode, cases=12, errors=0, restored=1)
    return ("\n".join(lines)+"\n").encode()


def decode(data):
    return h6.verify(data.decode().splitlines())


class HeadWindowTests(unittest.TestCase):
    def test_mirror_and_wrap(self):
        for hardware in (False, True):
            for start in (0, 2**32-130, 2**32-560, 2**32-2000):
                r = decode(receipt(hardware, start))
                self.assertEqual(r["timing_usable"], hardware)
                self.assertEqual(r["terminal"], h6.END if hardware else h6.FALLBACK)
                self.assertEqual(len(r["cases"]), 12)
                self.assertEqual(sum(len(c["pi"]) for c in r["cases"]), 40)
                self.assertEqual([c["id"] for c in r["cases"] if c["check"]["refined"]], [3, 8])
                self.assertEqual([p["row"] for p in r["cases"][3]["pi"]], [128, 128, 128, 17, 61])
                self.assertEqual([p["saw_busy"] for p in r["cases"][3]["pi"]], [True, True, False, True, False])
                self.assertEqual(r["cases"][0]["bands"][0]["inv"], (start-150) % 2**32)

    def reject(self, edits, physical=True):
        text = receipt(physical).decode()
        for old, new in edits:
            with self.subTest(old=old, new=new):
                self.assertIn(old, text)
                with self.assertRaises(ValueError):
                    decode(text.replace(old, new, 1).encode())

    def test_order_and_landing(self):
        self.reject([
            ("h6win28", "h6win29"), ("schema=1", "schema=2"), ("heap=507840", "heap=507841"),
            ("end=7782336", "end=7782335"), ("vi=288448", "vi=6962928"),
            ("ring=6962928", "ring=6962944"), ("raw1=7544832", "raw1=7536640"),
            ("held=9/10", "held=9/11"), ("arms=nz/wz", "arms=wz/nz"), ("format=w", "format=n"),
            ("seed=r", "seed=z"), ("pieces=5", "pieces=4"), ("piece=1", "piece=0"),
            ("cart=786432", "cart=786440"), ("dest=7297264", "dest=7028976"),
            ("bytes=22432", "bytes=22424"), ("row=17,", "row=61,"),
            ("band=10,row=17", "band=11,row=17"), ("cart=2207968", "cart=2185952"),
            ("bytes=128,", "bytes=127,"), ("band=12,row=128", "band=11,row=128"),
        ])

    def test_pi_rsp_and_folds(self):
        self.reject([
            ("wall=1300", "wall=1301"), ("wall1=1300", "wall1=1299"),
            ("busy_lo=130,", "busy_lo=70,"), ("first=1,", "first=5,"), ("last=8", "last=9"),
            ("busy_lo=0,", "busy_lo=630,"), ("first=8,last=8", "first=0,last=8"),
            ("idle=220,", "idle=315,"), ("len0=230,", "len0=219,"), ("len1=240,", "len1=285,"),
            ("idle=450,", "idle=503,"), ("idle=1240,", "idle=1301,"),
            ("inv=4294967146,", "inv=1,"), ("submit=40,", "submit=24,"),
            ("joined=300,", "joined=269,"), ("inv=330,", "inv=501,"),
            ("submit=555,", "submit=519,"), ("fold0=600,", "fold0=577,"),
            ("joined=945,", "joined=897,"), ("inv=960,", "inv=971,"),
            ("idle=9700,", "idle=9730,"), ("idle=9810,", "idle=9901,"),
            ("len0=10050,", "len0=9960,"), ("idle=10150,", "idle=10201,"),
            ("submit=2600,", "submit=1299,"),
        ])

    def test_handoff_and_answer(self):
        self.reject([
            ("on=1527119898,", "on=0,"), ("after=50795072,", "after=0,"),
            ("restored=1", "restored=0"), ("raw_bad=0", "raw_bad=1"),
            ("dot_bad=0", "dot_bad=1"), ("band_bad=0", "band_bad=1"),
            ("guard_bad=0", "guard_bad=1"), ("refined=1", "refined=0"),
            ("refined=2", "refined=0"), ("winner=1152", "winner=1469"),
            ("winner=1469", "winner=1152"), ("score=0x468b9a72", "score=0x468b9a73"),
            (h6.END, h6.FALLBACK), (h6.END, ""), (h6.END, "H6W,FAIL,stage=verify\n"+h6.END),
        ])
        self.reject([("on=0,", "on=1,"), (h6.FALLBACK, h6.END)], False)

    def test_dropped_or_duplicate(self):
        rows = receipt().splitlines(keepends=True)
        for index in (0, 1, 2, 3, 4, 5, 6, 9, 12, -1):
            for delta in ([], [rows[index], rows[index]]):
                broken = rows[:]
                del broken[index]
                if delta:
                    for line in delta:
                        broken.insert(index, line)
                with self.assertRaises(ValueError):
                    decode(b"".join(broken))


if __name__ == "__main__":
    unittest.main()
