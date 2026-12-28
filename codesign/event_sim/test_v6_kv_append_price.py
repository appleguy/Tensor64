"""Synthetic V6KA records with wrap, asymmetric controls and a discontinuity at 65."""
import json
import subprocess
import sys
import unittest

from . import v6_kv_append_price as ka


def receipt():
    cases, brackets = [], []
    for n in (4, 8, 16, 32, 64, 65, 96, 127, 128):
        brackets.append(dict(live=n, pre_min=1, pre_max=3, post_min=2, post_max=4))
        for mode, arms in (("main","hffhfhhf"), ("unroll","huuh"),
                           ("diag","hfu" if n in (64,65,128) else "")):
            for rep, arm in enumerate(arms):
                diag = mode == "diag"
                wall = (1000 + n + rep + (100 if n >= 65 else 0)
                        + (80 if mode == "unroll" else 0) + 3000*diag
                        + {"h":0, "f":-10, "u":20}[arm])
                append = 20 if arm == "h" else 27
                gap = 2 if arm == "h" else 3
                a = 2**32-22
                b = (a+append) % 2**32
                c = (b+gap) % 2**32
                cases.append(dict(live=n, mode=mode, rep=rep, arm=arm, append_start=a,
                                  append_end=b, start=c, end=c+wall, append=append, gap=gap,
                                  wall=wall, total=append+gap+wall, groups=4*diag, qk=700*diag,
                                  soft=100*diag, av=500*diag, kv_bad=0, out_bad=0))
    return dict(status="complete", evidence="physical-capture", target=ka.TARGET,
                state=ka.TARGET, rom_zhash=ka.ROM, readback_verified=True,
                sram_before="same", sram_after="same",
                result=dict(boot=dict(count_hz=46875000, build="v6ka28"), timing_usable=True,
                            cases=cases, brackets=brackets, terminal="V6KA,END,cases=117,errors=0"))


class TestAppendPrice(unittest.TestCase):
    def test_control_and_signed_adjacent_pairs(self):
        x = ka.score(receipt())
        main = x["paired"]["main"]["4"]
        self.assertEqual([p["wall"] for p in main["differences"]], [9,11,11,9])
        self.assertEqual(main["saved"],dict(append=-7, gap=-1, wall=10, total=2))
        self.assertEqual(x["curves"]["h"]["4"]["wall"],1007.5)
        self.assertEqual(x["curves"]["u"]["4"]["wall"],1105.5)
        self.assertEqual(x["paired"]["unroll"]["4"]["saved"]["wall"],-20)
        self.assertEqual(x["metrics"]["main_total_wins"],36)
        self.assertEqual(x["metrics"]["unroll_wall_losses"],18)
        self.assertEqual(set(x["diag"]),{"64","65","128"})
        self.assertEqual(x["diag"]["65"]["f"]["soft"],100)

    def test_clamp_round_and_reader_only(self):
        x = ka.score(receipt())
        ns = (1,4,7,64,65,66,127,128,129)
        self.assertEqual([ka.interpolate(x,"h",n) for n in ns],
                         [1008,1008,1011,1068,1169,1170,1231,1232,1232])
        with self.assertRaises(ValueError):
            ka.interpolate(x,"f",4.5)
        with self.assertRaises(ValueError):
            ka.interpolate(x,"g",4)

    def test_rejects_invalid_data(self):
        for field, val in (("evidence","emulator"), ("status","failed"),
                           ("rom_zhash","wrong"), ("sram_after","changed")):
            r = receipt()
            r[field] = val
            with self.subTest(field=field), self.assertRaises(ValueError):
                ka.score(r)
        for idx, field, val in ((0,"wall",2),(1,"kv_bad",1),(2,"arm","h"),
                                (3,"total",0),(4,"gap",8),(5,"qk",100),
                                (-1,"groups",0),(-2,"av",6000)):
            r = receipt()
            r["result"]["cases"][idx][field] = val
            with self.subTest(field=field), self.assertRaises(ValueError):
                ka.score(r)
        r = receipt()
        r["result"]["timing_usable"] = False
        with self.assertRaises(ValueError):
            ka.score(r)

    def test_cli(self):
        r = receipt()
        run = subprocess.run([sys.executable, "-B", "-m", ka.__name__], text=True,
                             input=json.dumps(r), capture_output=True, check=True)
        self.assertEqual(json.loads(run.stdout),ka.score(r))


if __name__ == "__main__":
    unittest.main()


# paired_capture · Codex GPT-6 · 01a2bb5d-14c9-7f92-932d-752994d74ae0 · trial-dlq.12.45.24.123
