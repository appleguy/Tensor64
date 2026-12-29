"""Regression cases generated without hardware or a stored receipt."""
import unittest

from validate_receipt import BUILD, validate


def receipt(mode):
    lines = [f"TBAQ,HOST,mode={mode},build={BUILD}",
             "TBAQ,PLAN,rows=64,batch=4,imem=264,upload=80,order=crrc"]
    for cols in (512, 768):
        for fixture in range(3):
            for n, arm in enumerate("crrc"):
                if n == 2:
                    lines.append(f"TBAQ,RAW,cols={cols},fixture={fixture},groups={2*cols},bad=0")
                detail = "setup=1,w=2,sp=3,ret=4,fold=5" if arm == "r" else "setup=0,w=0,sp=0,ret=0,fold=0"
                lines.append(f"TBAQ,CASE,cols={cols},fixture={fixture},mirror={n//2},arm={arm},"
                             f"start=4294967280,end=24,prep=10,{detail},fp_bad=0,guard=0")
    return "\r\n".join(lines + ["TBAQ,END,cases=24,bad=0", "TBAQ,IDLE,sp=0x00000003,idle=1,bad=0"])


class ReceiptTest(unittest.TestCase):
    def test_matches_modes_and_count_wrap(self):
        for mode in ("usb", "fallback"):
            result = validate(receipt(mode), mode)
            self.assertEqual([row["count"] for row in result["cases"]], [40]*24)
            self.assertEqual(sum(row["groups"] for row in result["raw"]), 7680)

    def test_rejects_invalid_input(self):
        good = receipt("usb")
        for bad in (good.replace("mode=usb", "mode=fallback"),
                    good.replace("build=" + BUILD, "build=deadbeef"),
                    good.replace("sp=0x00000003,idle=1", "sp=0x00000007,idle=1"),
                    good.rsplit("\r\n", 1)[0],
                    good.replace("sp=3", "sp=40", 1),
                    good.replace("mirror=0,arm=r", "mirror=0,arm=c", 1),
                    good.replace("fp_bad=0", "fp_bad=1", 1),
                    good + "\nTBAQ,FAIL,sp=0"):
            with self.subTest(bad=bad[-120:]), self.assertRaises(ValueError):
                validate(bad, "usb")


if __name__ == "__main__":
    unittest.main()
