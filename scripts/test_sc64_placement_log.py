"""Known wrap and seam placement on every arm, with no live operation."""
import unittest

from scripts.test_sc64_joint_log import runner
import sc64_placement_log as place


def synthetic():
    rows = ["PLACE,IMAGE,mode=image_c,boot=0x03071240,tuned=0x000f0028,"
            "fast_raw=0x5b000000,trace_raw=0x08000000,ok=1", place.PLAN]
    for number, label in enumerate(place.ORDER):
        name, mask = f"{label}_{number}", int(label[-1]) << 20
        size, phase = int(label[:2]) << 10, label[2]
        n = (4<<20)//size
        target = 194 if phase == "A" else 460
        stamp = lambda x: (x-245000) & place.MASK
        scan = lambda x: (target + x//2980*2) % 526
        t = 25
        pi = []
        for j in range(n):
            q = t + size*15//16
            pi.append(f"PLACE,PI,case={name},id={j},launch_lo={stamp(t)},len_lo={stamp(t+6)},"
                      f"launch_hi={stamp(t+9)},poll_lo={stamp(t+12)},status=1,"
                      f"busy_lo={stamp(q-10)},idle_hi={stamp(q+5)},final=8,join_hi={stamp(q+8)},"
                      f"vi={scan(q+10)},vi_hi={stamp(q+18)}")
            t = q+95
        rows += [f"PLACE,ARM,case={name},pass={number},phase={phase},mask={mask},chunk={size},"
                 f"fragments={n},cart=0x10080000,dram=0x58000",
                 f"PLACE,VI,case={name},control=0x3202,origin=0x43000,width=320,v_sync=525,"
                 f"v_start=0x00920192,x_scale=512,y_scale=1024,target={target}",
                 f"PLACE,TIME,case={name},pre_lo={stamp(0)},pre_line={target},pre_hi={stamp(9)},"
                 f"post_lo={stamp(t)},post_line={scan(t)},post_hi={stamp(t+6)},"
                 f"origin_end=0x43000,v_start_end=0x00920192",*pi,
                 f"PLACE,CHECK,case={name},pi_bytes=4194304,pi_bad=0,pi_guard=0,ok=1",
                 f"PLACE,PROFILE,pass={number},boot=0x03071240,data=0x000f0028,restored=0x03071240,"
                 "fast_on=0x5b06001f,fast_end=0x5b060002,fast_off=0x5b00001f,ok=1"]
    return ("\n".join(rows+[place.END,""])).encode()


class Placement(unittest.TestCase):
    def test_order(self):
        result = runner.logs.verify("pi-placement", synthetic())
        self.assertEqual(sum(len(c["pi"]) for c in result["cases"]),2560)
        for c in result["cases"]:
            chunk = c["chunk"]
            pi = c["pi"]
            self.assertEqual([p["cart"] for p in pi],list(range(0x10080000,0x10480000,chunk)))
            self.assertEqual(sorted(p["dram"] for p in pi),list(range(0x58000,0x458000,chunk)))
            self.assertEqual(pi[0]["dram"],0x58000+c["mask"])
            self.assertEqual(pi[len(pi)//2]["dram"],0x258000-c["mask"])

    def test_independent_scanout(self):
        low = synthetic()
        high = low.replace(b"0x43000", b"0x480000")
        result = runner.logs.verify("pi-scanout", high)
        self.assertEqual([c["view"]["origin"] for c in result["cases"]], [0x480000]*16)
        for name, raw in (("pi-placement",high), ("pi-scanout",low),
                          ("pi-scanout",high.replace(b"0x480000",b"0x458000")),
                          ("pi-scanout",high.replace(b"0x58000",b"0x58800"))):
            with self.subTest(name=name), self.assertRaises(ValueError):
                runner.logs.verify(name,raw)

    def test_contradictions(self):
        raw = synthetic()
        for a,b in ((b"pre_line=194",b"pre_line=460"),(b"mask=2097152",b"mask=0"),
                    (b"origin_end=0x43000",b"origin_end=0x96000"),(b"pi_bad=0",b"pi_bad=1"),
                    (b"pi_guard=0",b"pi_guard=2"),(b"vi_hi=",b"vi_hi=1,x="),
                    (b"status=1",b"status=4"),(b"dram=0x58000",b"dram=0x57800"),
                    (b"y_scale=1024",b"y_scale=0"),(b"v_sync=525",b"v_sync=50"),
                    (b"fast_end=0x5b06",b"fast_end=0x5b00")):
            self.assertIn(a, raw)
            with self.subTest(a=a), self.assertRaises(ValueError):
                runner.logs.verify("pi-placement",raw.replace(a,b,1))
