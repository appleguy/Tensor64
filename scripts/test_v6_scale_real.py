"""Offline V6Q scale sweep, including wraparound and fixed-only edge cases."""
import io
import unittest

from scripts.test_q8_capture import runner
import v6_scale_real_log as v


def sample():
    lines = [v.BOOT,v.PLAN]
    for kind, a1, w1, o0, o1 in (("s6",0,0,0xf60,0), ("d6",0x120,0x8c0,0xf40,0xf60)):
        lines.append(f"V6Q,DMEM,kind={kind},a0=0,a1={a1:#06x},w0=0x0240,w1={w1:#06x},"
                     f"o0={o0:#06x},o1={o1:#06x},act=288,tile=1664,out=32,const=0x0fa0,cfg=0x0fc0")
    for i in range(20):
        name, n, cols, tiles = ("dn6",64,512,16) if i < 10 else ("head6",104,768,39)
        j = i % 10
        mode = "half" if j in (0,3,4,7) else "fixed"
        banks = 1 if j in (0,1,6,7,8) else 2
        start = i*50000 - 500
        lines.append(f"V6Q,CASE,case={i},shape={name},mode={mode},banks={banks},edge={int(j>=8)},"
                     f"rows={n},cols={cols},tiles={tiles},start={start%2**32},"
                     f"prime_end={start+700},tail_start={start+44000},end={start+44500}")
        lines.append(f"V6Q,CHECK,case={i},raw={tiles*8},logits={n},errors=0,guards=0,dmem=0,input=0")
    return ("\n".join([*lines,v.END])+"\n").encode()


class Scales(unittest.TestCase):
    target = "v6-scale-real"

    def test_wire_terminal(self):
        wire = runner.Wire(None,io.BytesIO(),self.target)
        wire.listening = True
        data = sample()
        for offset in range(0,len(data),127):
            part = data[offset:offset+127]
            wire.debug(b"\x01"+len(part).to_bytes(3,"big")+part)
        self.assertEqual(wire.result(self.target,0)["terminal"],v.END)
        wire.text = bytearray(b"V6Q,END,cases=19,errors=1\n")
        with self.assertRaisesRegex(ValueError,"unsuccessful guest terminal"):
            wire.result(self.target,0)

    def test_sweep(self):
        self.assertEqual(runner.IMAGES[self.target][0],278528)
        out = runner.logs.verify(self.target,sample())
        self.assertFalse(out["timing_usable"])
        self.assertEqual(out["dmem"]["d6"]["w1"],0x8c0)
        cases = out["cases"]
        self.assertEqual([c["case"] for c in cases if c["first_in_shape"]],[0,10])
        self.assertEqual([c["case"] for c in cases if c["edge"]],[8,9,18,19])
        self.assertEqual([sum(c["check"][k] for c in cases) for k in ("raw","logits")],[4400,1680])
        self.assertEqual([cases[0][k] for k in ("prime","body","tail","wall")],[700,43300,500,44500])

    def test_reject(self):
        good = sample()
        for a,b in ((b"v6scale27",b"bad"),(b"single/dual",b"single/single"),
                    (b"kind=d6",b"kind=s6"),(b"w1=0x08c0",b"w1=0x08b0"),
                    (b"case=0",b"case=3"),(b"shape=head6",b"shape=dn6"),
                    (b"mode=half",b"mode=fixed"),(b"banks=1",b"banks=2"),
                    (b"edge=1",b"edge=0"),(b"fixed,banks=1,edge=1",b"half,banks=1,edge=1"),
                    (b"rows=104",b"rows=128"),(b"cols=768",b"cols=512"),(b"tiles=39",b"tiles=48"),
                    (b"start=4294966796",b"start=4294967296"),(b"prime_end=200",b"prime_end=43500"),
                    (b"tail_start=43500",b"tail_start=199"),(b"end=44000",b"end=2147483648"),
                    (b"CHECK,case=19",b"CHECK,case=18"),(b"raw=312",b"raw=311"),
                    (b"logits=64",b"logits=63"),(b"errors=0",b"errors=1"),
                    (b"guards=0",b"guards=1"),(b"dmem=0",b"dmem=1"),(b"input=0",b"input=1"),
                    (b"END,cases=20",b"END,cases=19")):
            with self.subTest(field=a):
                self.assertIn(a,good)
                with self.assertRaises(ValueError):
                    runner.logs.verify(self.target,good.replace(a,b,1))
        for bad in (good[:-1],good+good,good.split(b"V6Q,CHECK",1)[0]+v.END.encode()+b"\n"):
            with self.assertRaises(ValueError):
                runner.logs.verify(self.target,bad)


# Author · paired_capture · Codex GPT-6 · 01a2bb5d-14c9-7f92-932d-752994d74ae0 · trial-dlq.12.45.23.2
