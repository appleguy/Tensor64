"""Exercise the capture entry points without any attached hardware."""
import unittest

from scripts.test_q8_capture import runner


def packet(prefix):
    lines = []
    def emit(kind, **keys):
        fields = ",".join(f"{k}={v}" for k,v in keys.items())
        lines.append(f"{prefix},{kind},{fields}")
    return lines,emit


def pair():
    lines,emit = packet("V6M")
    lines.extend(("V6M,BOOT,build=v6pair27,memory=8388608",
                  "V6M,PLAN,shapes=gate4/up4/dn4,arms=s/r/r/s,diag=s/r,rows=2,pi=0"))
    for i in range(18):
        shape = ("gate4","up4","dn4")[i//6]
        arm = "srrssr"[i%6]
        n = 48 if i<12 else 32
        emit("CASE",id=i,shape=shape,arm=arm,diag=int(i%6>=4),tiles=n,acts=n//8,
             weights=n if arm=="s" else n//2,returns=n,start=2**32-10,prime_end=4,tail_start=500,end=510)
        emit("CHECK",id=i,raw=16*n,logits=128,errors=0,rd=0,dm=0,input=0)
        if i%6>=4:
            emit("WAIT",id=i,full=20,full_n=2,join=30,join_n=10)
    emit("END",cases=18,errors=0)
    return ("\n".join(lines)+"\n").encode()


def signed():
    lines,emit = packet("V6X")
    off,active = 0x5b000000,0x5b060000
    boot,tuned = 0x03071240,0x000f0028
    emit("IMAGE",mode="image_c",boot=boot,tuned=tuned,fast_raw=off,trace_raw=0x08000000,ok=1)
    emit("BOOT",build="v6signedpi27",memory=8388608,schema=1,cases=48)
    for i in range(48):
        shape,tiles,n = ("dn6",16,64) if i<16 else ("head6",39,104)
        scale = "signed" if i<32 else "fixedpos" if i<40 else "legacypos"
        j = i%16 if i<32 else i%8
        if not j:
            emit("PREP",shape=shape,scale=scale,bytes=1680*tiles,repack=1024,act=512,setup=10)
        bank = "ssddddssddssssdd"[j] if i<32 else "d"
        arm = ("iaaiiaaiaiiaaiia" if i<32 else "iaaiaiia")[j]
        a = int(arm=="a")
        emit("PROFILE",id=i,mode="image_c",boot=boot,data=tuned,restored=boot,fast_on=active,
             fast_end=active,fast_off=off,window=20000,ok=1)
        emit("CASE",id=i,shape=shape,scale=scale,bank=bank,arm=arm,warm=int(j>0),tiles=tiles,
             bytes=a*tiles*1680,setup=512,issue=50,work=19000,tail=100,total=19150)
        emit("STAMP",id=i,start=2**32-10,work_start=40,prime_end=100,tail_start=18000,sp_end=19000,
             work_end=19040,end=19140)
        emit("PI",id=i,wr_len=a*(tiles*1680-1),len=a*10,len_end=a*15,first=a,last=a,final=0,
             busy=a,busy_lo=a*19060,idle_hi=a*19100)
        emit("CHECK",id=i,raw=tiles*8,logits=n,raw_bad=0,logit_bad=0,guard_bad=0,dmem_bad=0,
             input_bad=0,pi_bad=0,ok=1)
    emit("END",mode="image_c",cases=48,errors=0,restored=1)
    return ("\n".join(lines)+"\n").encode()


class PairedRuns(unittest.TestCase):
    def test_streamed_decoders(self):
        from scripts.run_q8_mac import SOURCES
        modules = list(SOURCES)
        for name in ("v6_signed_pi_log","v6_prefill_pair_log"):
            self.assertLess(modules.index(name),modules.index("q8_capture_log"))

    def reject(self, fixture, data, changes):
        for before,after in changes:
            self.assertIn(before,data)
            with self.subTest(before=before),self.assertRaises(ValueError):
                runner.logs.verify(fixture,data.replace(before,after,1))

    def test_pair(self):
        name = "v6-prefill-pair"
        self.assertEqual(runner.IMAGES[name][0],278528)
        data = pair()
        r = runner.logs.verify(name,data)
        self.assertFalse(r["timing_usable"])
        self.assertEqual(r["cases"][0]["wall"],520)
        self.assertEqual(sum("wait" in c for c in r["cases"]),6)
        self.reject(name,data,[(b"weights=24",b"weights=48"),(b"prime_end=4",b"prime_end=501"),
                               (b"rd=0",b"rd=1"),(b"full=20",b"full=500"),(b"diag=1",b"diag=0")])

    def test_signed(self):
        name = "v6-signed-pi"
        self.assertEqual(runner.IMAGES[name][0],999424)
        data = signed()
        r = runner.logs.verify(name,data)
        self.assertTrue(r["timing_usable"])
        self.assertEqual(sum(c["bytes"] for c in r["cases"]),8*26880+16*65520)
        self.assertEqual(r["cases"][0]["epilogue"],40)
        self.reject(name,data,[(b"wr_len=65519",b"wr_len=65520"),(b"scale=legacypos",b"scale=signed"),
                               (b"arm=a",b"arm=i"),(b"sp_end=19000",b"sp_end=19040"),
                               (b"total=19150",b"total=19149"),(b"raw_bad=0",b"raw_bad=1"),
                               (b"busy_lo=19060",b"busy_lo=70"),(b"restored=1\n",b"restored=0\n")])


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24
