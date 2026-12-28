"""Offline V6D replay with the observed Q4 body exception coordinates."""
import unittest

from scripts.test_q8_capture import runner, run_q8_mac
from scripts.test_v6_paired_runs import packet


def receipt(physical=True):
    lines,emit = packet("V6D")
    boot,tuned = 0x03071240,0x000f0028
    mode = "image_c" if physical else "fallback"
    off,on = (0x5b000000,0x5b060000) if physical else (0,0)
    emit("IMAGE",mode=mode,boot=boot,tuned=tuned,fast_raw=off,trace_raw=0x08000000 if physical else 0,ok=1)
    emit("BOOT",build="v6body27",memory=8388608,schema=1,cases=24)
    emit("PLAN",shapes="q2b10/k10b1/o",arms="wi/si/sa/wa/wa/sa/si/wi",bank="d",
         bytes=28416,cart="0x10081000",dram="0x00600040")
    indices = {"q2b10":[(0,1),(0,2)],
               "k10b1":[(1,1),(2,1),(3,0),(3,2),(7,0),(7,1),(7,2),(12,2)],"o":[]}
    i = 0
    for shape,locations in indices.items():
        mask = sum(1<<k for k in {8*s+r//8 for r,s in locations})
        emit("PREP",shape=shape,repack=243691,act=16432,setup=78)
        emit("BAND",shape=shape,exceptions=len(locations),mask=f"0x{mask:06x}")
        for j,(scale,arm) in enumerate(zip("wsswwssw","iiaaaaii")):
            active = int(arm=="a")
            emit("PROFILE",id=i,mode=mode,boot=boot,data=tuned if physical else boot,restored=boot,
                 fast_on=on,fast_end=on,fast_off=off,window=23100,ok=1)
            emit("CASE",id=i,shape=shape,scale=scale,bank="d",arm=arm,warm=int(bool(j)),tiles=24,
                 bytes=28416*active,issue=130,work=19600,tail=2970,total=22700)
            t = i*25000-70
            emit("STAMP",id=i,start=t%2**32,work_start=t+130,prime_end=t+330,tail_start=t+19160,
                 sp_end=t+19560,work_end=t+19730,end=t+22700)
            pending = active and j%2
            emit("PI",id=i,len=70*active,len_end=95*active,first=active,last=pending,final=0,busy=active,
                 busy_lo=19750 if pending else 110*active,idle_hi=22600*active)
            emit("CHECK",id=i,raw=384,logits=64,raw_bad=0,logit_bad=0,guard_bad=0,dmem_bad=0,
                 input_bad=0,pi_bad=0,ok=1)
            i+=1
    emit("END",mode=mode,cases=24,errors=0,restored=1)
    return ("\n".join(lines)+"\n").encode()


class BodyScale(unittest.TestCase):
    fixture = "v6-body-scale"

    def test_bundle(self):
        self.assertEqual(runner.IMAGES[self.fixture],(
            557056,"04a5986f8d0659a9893b50b2785f7b2e08501950f240b006de796fea84030302"))
        sources = list(run_q8_mac.SOURCES)
        self.assertLess(sources.index("v6_signed_pi_log"),sources.index("v6_body_scale_log"))
        self.assertLess(sources.index("v6_body_scale_log"),sources.index("q8_capture_log"))

    def test_shared_replay(self):
        for physical in (False,True):
            result = runner.logs.verify(self.fixture,receipt(physical))
            self.assertEqual(result["timing_usable"],physical)
            self.assertEqual(len(result["profiles"]),24)
            self.assertEqual([v["mask"] for v in result["bands"].values()],[0x010100,0x030101,0])
            cases = result["cases"]
            self.assertEqual([c["id"] for c in cases if not c["warm"]],[0,8,16])
            self.assertEqual(cases[0]["stamp"]["work_start"],60)
            self.assertEqual(sum(c["bytes"] for c in cases),340992)
            self.assertEqual(sum(c["check"]["raw"] for c in cases),9216)
            self.assertEqual(sum(c["check"]["logits"] for c in cases),1536)
            for c in cases:
                self.assertEqual((c["prime"],c["body"],c["drain"],c["epilogue"]),(200,18830,400,170))
                self.assertEqual(c["work"],c["prime"]+c["body"]+c["drain"]+c["epilogue"])
                self.assertEqual(c["total"],c["issue"]+c["work"]+c["tail"])

    def test_invalid(self):
        raw = receipt()
        for src,dst in ((b"schema=1",b"schema=2"),(b"v6body27",b"v6bank27"),(b"cases=24",b"cases=23"),
                        (b"q2b10/k10b1/o",b"q/k/o"),(b"arms=wi/si",b"arms=si/wi"),(b"bank=d",b"bank=s"),
                        (b"0x10081000",b"0x10080000"),(b"0x00600040",b"0x00600000"),(b"act=16432",b"act=0"),
                        (b"exceptions=8",b"exceptions=7"),(b"0x030101",b"0x030001"),(b"0x010100",b"0x010001"),
                        (b"shape=o,exceptions=0",b"shape=o,exceptions=1"),(b"window=23100",b"window=22700"),
                        (b"PROFILE,id=1,",b"PROFILE,id=0,"),(b"fast_on=1527119872",b"fast_on=0"),
                        (b"scale=w",b"scale=s"),(b"arm=a",b"arm=i"),(b"tiles=24",b"tiles=8"),
                        (b"warm=0",b"warm=1"),(b"tiles=24,bytes=28416",b"tiles=24,bytes=27648"),
                        (b"STAMP,id=0",b"STAMP,id=1"),(b"work_start=60,",b"work_start=61,"),
                        (b"sp_end=19490",b"sp_end=19660"),(b"tail_start=19090",b"tail_start=19491"),
                        (b"total=22700",b"total=22701"),(b"len_end=95",b"len_end=200"),
                        (b"busy_lo=19750",b"busy_lo=19000"),(b"idle_hi=22600",b"idle_hi=22701"),
                        (b"len=0,",b"len=5,"),(b"last=0,final=0",b"last=0,final=8"),
                        (b"CHECK,id=23",b"CHECK,id=22"),(b"raw=384",b"raw=192"),(b"logits=64",b"logits=0"),
                        (b"errors=0",b"errors=1"),(b"restored=1\n",b"restored=0\n")):
            with self.subTest(src=src):
                self.assertIn(src,raw)
                with self.assertRaises(ValueError):
                    runner.logs.verify(self.fixture,raw.replace(src,dst,1))
        for name in ("raw","logit","guard","dmem","input","pi"):
            key = (name+"_bad=").encode()
            with self.subTest(name=name),self.assertRaises(ValueError):
                runner.logs.verify(self.fixture,raw.replace(key+b"0",key+b"1",1))


# Author · paired_capture · Codex GPT-6 · 01a2bb5d-14c9-7f92-932d-752994d74ae0 · trial-dlq.12.45.24.42
