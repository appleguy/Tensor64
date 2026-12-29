"""Synthetic decoder controls. Never consume a device or capture."""
import unittest

import tile_receipt


def rows(aux):
    lines = [f"TBQT,BOOT,build=tbqt29,aux={aux},boot=0x03071240,final=0x03071240,drain=1"]
    extra, waits = [], []
    for i in range(24):
        fmt, width, nr, size = tile_receipt.PLAN[i//4]
        arm = "cnnc"[i%4]
        n = nr//8*(width//256)
        after = 1 + fmt + (20 if arm == "n" else 0)
        lines.append(f"TBQT,CASE,id={i},fmt={fmt},rows={nr},bytes={size},strip=0,prep=33,"
                     f"before=0,after={after},t0=201,t1=180,t2=202,t3=203,t4=182")
        extra.append(f"TBQT,EXTRA,id={i},arm={arm},asp=22,raw={n*(8 if fmt else 16)},drain=3")
        for k in (2,3):
            waits.append(f"TBQT,WAIT,id={i},k={k},n={n},busy=1,sum=60,max=4,lower=0,lmax=0,"
                         f"first=4,next=2,dma={2*n+width//256},dbusy=2,dsum=61,ready=8,"
                         f"folds={n},fold=60,final=2")
    return lines+extra+waits+[tile_receipt.END]


class Receipts(unittest.TestCase):
    def test_signed_pairs(self):
        from score_tiles import summarize
        cases = tile_receipt.validate(rows(0), physical=False)
        # Keep the two reversed pairs separate. The instrumented samples
        # must not enter the warm result or the first-use subtotal.
        for r, t in zip(cases["cases"], (130, 110, 115, 109)):
            r["warm"] = t
        out = summarize(cases)
        self.assertEqual(out["timed_outputs"], 9920)
        self.assertEqual(out["postflight_outputs"], 1984)
        self.assertEqual(out["groups"]["gup4"]["paired_warm_n_minus_c"], [-20, 6])
        self.assertEqual(out["groups"]["dn6"]["c"]["cpu_first_sum"], 237)

    def test_modes(self):
        for physical in (True, False):
            log = rows(int(physical))
            result = tile_receipt.validate(log, physical=physical)
            self.assertEqual(len(result["cases"]), 24)
            self.assertEqual(sum(c["raw"] for c in result["cases"]), 8256)
            self.assertEqual(result["cases"][0]["warm"],181)
            with self.assertRaises(ValueError):
                tile_receipt.validate(log, physical=not physical)

    def test_rejections(self):
        src = "\n".join(rows(1))
        for old, new in (("arm=c","arm=n"), ("drain=3","drain=0"), ("after=21","after=1"),
                         ("raw=768","raw=767"), ("fold=60","fold=192"), ("k=3,","k=2,"),
                         ("bytes=65520","bytes=65536"),
                         ("dma=99","dma=96"), ("n=48,","n=47,"), ("first=4","first=5"),
                         ("prep=33","prep=-1"), ("bad=0","bad=1")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                tile_receipt.validate(src.replace(old, new, 1))
        with self.assertRaises(ValueError):
            tile_receipt.validate(src+"\n"+tile_receipt.END)


if __name__ == "__main__":
    unittest.main()
