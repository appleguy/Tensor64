"""Small, in-memory controls for the physical PI + CPU capture interface."""
import unittest

from scripts.test_sc64_joint_log import runner
import sc64_combine_log as combine


def fixture():
    rows = ["COMB,IMAGE,mode=image_c,boot=0x03071240,tuned=0x000f0028,"
            "fast_raw=0x5b000000,trace_raw=0x08000000,ok=1",combine.PLAN]
    for i in range(64):
        j=i%32
        j=min(j,31-j)
        variant="orig" if j%2==0 else "shift"
        n=(4096,23552,27648,0,23552,23552,27648,27648)[j//2]
        mode=("pi","pi","pi","cpu","serial","overlap","serial","overlap")[j//2]
        t=lambda x:(x-1000)&0xffffffff
        cart=0 if n==0 else 0x1009f000 if n==4096 else 0x100a0000
        dram=0 if n==0 else 0x64000 if n==23552 else 0x63000
        a=b=0
        lo=ln=hi=poll=busy=done=join=flag=final=0
        if n:
            lo,ln,hi=map(t,(35,41,50))
            poll=t(70 if mode!="overlap" else 25070)
            flag=int(mode!="overlap" or n==27648)
            busy=t(n+50) if flag else poll
            done=max(n+60,25090 if mode=="overlap" else 0)
            join,done=t(done+10),t(done)
            final=8
        if mode!="pi":
            start=60 if mode!="serial" else n+105
            a,b=t(start),t(start+25000)
        rows += [
            f"COMB,ARM,case=c{i},pass={i},layout={variant},mode={mode},bytes={n},cart={cart},dram={dram}",
            f"COMB,VI,case=c{i},control=0x3202,origin=0x2dda40,width=640,v_sync=525,"
            "v_start=0x002501ff,x_scale=1024,y_scale=1024,target=194",
            f"COMB,TIME,case=c{i},pre_lo={t(0)},pre_line=194,pre_hi={t(8)},post_lo={t(54000)},"
            f"post_line=230,post_hi={t(54001)},origin_end=0x2dda40,v_start_end=0x002501ff",
            f"COMB,SPAN,case=c{i},start={t(24)},combine_lo={a},combine_hi={b},end={t(53300)}",
            f"COMB,PI,case=c{i},launch_lo={lo},len_lo={ln},launch_hi={hi},poll_lo={poll},status={flag},"
            f"busy_lo={busy},idle_hi={done},final={final},join_hi={join}",
            f"COMB,CHECK,case=c{i},pi_bytes={n},pi_bad=0,pi_guard=0,row_bad=0,row_guard=0,"
            "output_bad=0,frame_bad=0,frame_guard=0,ok=1",
            f"COMB,PROFILE,pass={i},boot=0x03071240,data=0x000f0028,restored=0x03071240,"
            "fast_on=0x5b06001f,fast_end=0x5b060002,fast_off=0x5b00001f,ok=1"]
    return ("\n".join(rows+[combine.END,""])).encode()


class Combine(unittest.TestCase):
    def test_order_and_wrapped_count(self):
        cases=runner.logs.verify("pi-combine",fixture())["cases"]
        self.assertEqual(len(cases),64)
        self.assertEqual(cases[0]["pi"]["dram"],0x63000)
        self.assertEqual(cases[63]["pi"]["cart"],0x1009f000)
        self.assertIsNone(cases[6]["pi"])
        self.assertEqual(cases[6]["span"]["combine_lo"],60)
        self.assertEqual(cases[10]["pi"]["service"][0],0)
        self.assertGreater(cases[14]["pi"]["service"][0],25000)

    def test_bad_guards_and_order(self):
        rows=fixture()
        for field,value in [(b"output_bad=0",b"output_bad=1"), (b"pi_guard=0",b"pi_guard=1"),
                            (b"row_guard=0",b"row_guard=1"),(b"frame_guard=0",b"frame_guard=2"),
                            (b"layout=shift",b"layout=orig"),(b"target=194",b"target=196"),
                            (b"combine_hi=0",b"combine_hi=75"),(b"final=8",b"final=9"),
                            (b"mode=overlap",b"mode=serial"),(b"poll_lo=24070",b"poll_lo=20002"),
                            (b"launch_lo=0",b"launch_lo=80"),(b"dram=405504",b"dram=405512"),
                            (b"COMB,PI,case=c28",b"COMB,PI,case=c29")]:
            with self.subTest(field=field):
                self.assertIn(field,rows)
                with self.assertRaises(ValueError):
                    runner.logs.verify("pi-combine",rows.replace(field,value,1))
        with self.assertRaises(ValueError):
            runner.logs.verify("pi-wide",rows)

# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.22
