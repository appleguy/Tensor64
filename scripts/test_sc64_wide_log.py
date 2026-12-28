"""Exercise the 72-arm wide experiment at the normal offline replay boundary."""
import unittest

from scripts.test_sc64_joint_log import runner
import sc64_wide_log as wide


def fixture():
    lines = ["WIDE,IMAGE,mode=image_c,boot=0x03071240,tuned=0x000f0028,"
             "fast_raw=0x5b000000,trace_raw=0x08000000,ok=1", wide.PLAN]
    for number in range(72):
        j = min(number, 71-number)
        frame = j % 3
        origin = (0x292a00, 0x2dda40, 0x700000)[frame]
        chunk, n, stride = [(27648, 64, 28672), (80640, 16, 81920), (52224, 32, 53248)][j//12]
        case = f"w{number}"
        stamp = lambda x: (x-80000) & 0xffffffff
        scan = lambda x: (194 + 2*(x//2980)) % 526
        pi, t = [], 50
        for i in range(n):
            q = t + chunk*15//16
            pi.append(f"WIDE,PI,case={case},id={i},launch_lo={stamp(t)},len_lo={stamp(t+5)},"
                      f"launch_hi={stamp(t+8)},poll_lo={stamp(t+13)},status=1,"
                      f"busy_lo={stamp(q-8)},idle_hi={stamp(q+4)},final=8,join_hi={stamp(q+6)},"
                      f"vi={scan(q+10)},vi_hi={stamp(q+18)}")
            t = q+90
        lines += [f"WIDE,ARM,case={case},pass={number},frame={frame},rot={j//3%4},chunk={chunk},"
                  f"fragments={n},per_page={n//16},stride={stride},cart=0x10080000",
                  f"WIDE,VI,case={case},control=0x3202,origin={origin},width=640,v_sync=525,"
                  "v_start=0x002501ff,x_scale=1024,y_scale=1024,target=194",
                  f"WIDE,TIME,case={case},pre_lo={stamp(0)},pre_line=194,pre_hi={stamp(9)},"
                  f"post_lo={stamp(t)},post_line={scan(t)},post_hi={stamp(t+6)},"
                  f"origin_end={origin},v_start_end=0x002501ff", *pi,
                  f"WIDE,CHECK,case={case},pi_bytes={n*chunk},pi_bad=0,pi_guard=0,"
                  "frame_bad=0,frame_guard=0,ok=1",
                  f"WIDE,PROFILE,pass={number},boot=0x03071240,data=0x000f0028,restored=0x03071240,"
                  "fast_on=0x5b06001f,fast_end=0x5b060002,fast_off=0x5b00001f,ok=1"]
    return ("\n".join(lines+[wide.END, ""])).encode()


class Wide(unittest.TestCase):
    def test_address_coverage_and_wrap(self):
        runs = runner.logs.verify("pi-wide", fixture())["cases"]
        self.assertEqual(len(runs), 72)
        self.assertEqual(sum(len(c["pi"]) for c in runs), 2688)
        for c in runs:
            self.assertEqual(c["pi"], runs[71-c["arm"]["pass"]]["pi"])
            self.assertGreater(c["pi"][-1]["join_hi"], 80000)
            self.assertEqual(c["pi"][0]["dram"], wide.WINDOWS[c["rot"]])
            self.assertEqual({p["cart"] >> 17 for p in c["pi"]}, set(range(2052,2068)))
            ends = {base: base for base in wide.WINDOWS}
            for p in c["pi"]:
                self.assertLessEqual((p["cart"] % 131072)+p["bytes"], 131072)
                base = wide.WINDOWS[(p["id"]+c["rot"])%4]
                self.assertGreaterEqual(p["dram"], ends[base])
                ends[base] = p["dram"] + p["bytes"]
                self.assertLessEqual(ends[base], base+458752)

    def test_reject_drift_or_corruption(self):
        raw = fixture()
        for key, value in (("per_page", 3), ("frame", 2), ("rot", 1), ("x_scale", 512),
                           ("y_scale", 512), ("width", 320), ("origin_end", 0), ("target", 198),
                           ("pre_line", 196), ("pi_bad", 1), ("frame_guard", 1),
                           ("frame_bad", 2), ("pi_guard", 1), ("status", 4),
                           ("vi_hi", 100), ("fast_end", 0), ("post_line", 530)):
            prefix = (","+key+"=").encode()
            before, rest = raw.split(prefix, 1)
            old = rest.split(b",", 1)[0].split(b"\n", 1)[0]
            with self.subTest(key=key), self.assertRaises(ValueError):
                runner.logs.verify("pi-wide", before+prefix+str(value).encode()+rest[len(old):])
        with self.assertRaises(ValueError):
            runner.logs.verify("pi-placement", raw)
