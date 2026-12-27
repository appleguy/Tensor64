"""Exercise the word decoder, instructions and accounting independently of a ROM."""
import struct
import unittest

from .q8_issue_score import ARMS, STAGES, score
from .rsp_q8_issue import decode, forecast, model


def fake():
    sequence = []
    for arm in ARMS:
        original = arm.startswith("a")
        bands = []
        for cols, winner in ((768, 80), (512, 75)):
            parts = dict.fromkeys(STAGES, 20)
            parts["wait"] += 2 if original else 0
            parts["reduce"] += 5 if original == (cols == 768) else 0
            bands.append(dict(**parts, total=sum(parts.values()), tiles=cols//16, early=cols//16-1,
                              winner=winner, cols=cols, errors=0))
        sequence.append(dict(case=arm, raw=dict(run=128*(30 if original else 27), calls=128,
                                              errors=0), bands=bands))
    return dict(mode="issue", timing_usable=True, unit="Count", repeats=128, logits=2048, cases=sequence)


class IssueTest(unittest.TestCase):
    def test_decode(self):
        self.assertEqual(decode(0xc9182001), "lqv $v24, 16(t0)")
        self.assertEqual(decode(0xc9233003), "lpv $v03, 24(t1)")
        self.assertEqual(decode(0x4b180787), "vmudh $v30, $v00, $v24.e0")
        self.assertEqual(decode(0x4bf93f8f), "vmadh $v30, $v07, $v25.e7")
        self.assertEqual(decode(0x4b0007dd), "vsar $v31, acc0")
        self.assertEqual(decode(0xe95e2001), "sqv $v30, 16(t2)")
        self.assertEqual(decode(0x256bffff), "addiu t3, t3, -1")
        with self.assertRaises(ValueError):
            decode(0)

    def test_timing_with_made_up_loop(self):
        # Same work per block, deliberately poor ordering with all loads first.
        words = [0x24080000, 0x24090200, 0x240a0a00, 0x240b0008]
        words += [0xc9182000 + (i<<16) + i for i in range(4)]
        words += [0xc9203000 + (i%8<<16) + i for i in range(32)]
        words += [0x4b180787] + [0x4b18078f]*31
        words += [0x4b0007dd, 0x4b20079d, 0xe95f2000, 0xe95e2001,
                  0x25080040, 0x25290100, 0x256bffff, 0x1d60ffb4,
                  0x254a0020, 0x40803800, 13, 0]
        data = struct.pack(">84I", *words)
        result = model(data)
        self.assertEqual(result["instructions"], 616)
        self.assertEqual(result["stall_cycles"]["taken_branch"], 7)
        self.assertEqual(forecast(data*2)["saved_count"], 0)
        with self.assertRaises(ValueError):
            model(data[:-4])
        with self.assertRaises(ValueError):
            forecast(data)

    def test_pair_directions_and_work(self):
        result = score(fake(), prior={"saved_count": 2})
        m = result["metrics"]
        self.assertEqual(m["raw_residual"], 1)
        self.assertEqual(m["w768_wins"], 4)
        self.assertEqual(m["w512_wins"], 0)
        self.assertEqual(m["w512_count"], -3)
        self.assertEqual(m["w768_count"], 7)
        self.assertEqual(result["widths"][768]["bytes_out"], 48 * 256)
        self.assertEqual(result["widths"][512]["bytes_in"], 32 * (2048 + 512))

    def test_reject_corruption(self):
        capture = fake()
        capture["cases"][2]["bands"][1]["wait"] += 1
        with self.assertRaises(ValueError):
            score(capture)
        with self.assertRaises(ValueError):
            score({**fake(), "mode": "packet"}, prior={"saved_count": 2})


if __name__ == "__main__":
    unittest.main()
