"""B42 calibration replay with synthetic timestamps and live-shaped masks."""
import unittest
import plan_observation as obs
from test_first_collection import first_wire


def transition_wire(tokens=(31,33,7)):
    raw = []
    for line in first_wire(tokens).splitlines():
        fields = line.split(",")
        tag = fields[1]
        if tag not in ("QUEUE","RING","JOINT","DCACHE","SCALE","IDS"):
            raw.append(line)
            continue
        d = dict(x.split("=",1) for x in fields[2:])
        i = int(d.get("i",0))
        if tag == "QUEUE":
            d.update(peak=2)
        if tag == "RING":
            d.update(ahead=int(d["posted"])//28)
        if tag == "JOINT" and i>=2:
            d.update(slot0=307,slot1=1,overlap=1)
        if tag == "DCACHE" and i>=2 and int(d["slot"])<2:
            sign = 1 if d["slot"]=="1" else -1
            d.update(calls=int(d["calls"])+sign,bytes=int(d["bytes"])+65536*sign,
                     indexed=int(d["indexed"])+int(i==2 and sign==1))
        if tag == "SCALE" and i>=2:
            if d["slot"]=="1":
                d.update(full=int(i==2),h=int(i>2))
            else:
                d.update(h=306)
        if tag == "IDS":
            raw.append("TBDS,CALCLK,hz=46875000,pairs=32,cost=96")
            for k in range(2 if len(tokens)>1 else 0):
                for j in (0,1):
                    t = 100 + k*200 + 40*j
                    r = dict.fromkeys(obs.CAL_FIELDS.split(),0)
                    r.update(i=2,kind=k,j=j,epoch=1,issue=t,status=1,poll=t+2,busy=1,
                             idle=t+4,ack=t+5,restore=t+6,enter=t+10,fold=t+25)
                    if k:
                        r.update(slot=j,src=0x10800800+65536*j,lba=16137953+128*j,pi=65536,valid=65520)
                        if j:
                            r.update(issue=308)
                    else:
                        r.update(e=3,src=0x12000800+0x8000*j,lba=(16194584,16205486)[j]+3*448,
                                 sd=28672,pi=28672,valid=28416,seq=100+j,head=101+j,
                                 admit=10+j*3,tail=11+j*3,wait=t-10,seen=t-9,ready=t-1)
                    raw.append("TBDS,CAL,"+",".join(f"{k}={v}" for k,v in r.items()))
        raw.append("TBDS,"+tag+","+",".join(f"{k}={v}" for k,v in d.items()))
    return "\n".join(raw)+"\n"


def read(text):
    return obs.validate(text, fixture=obs.TRANSITION_FIXTURE, rom_zhash=obs.TRANSITION_ROM)


class Probe(unittest.TestCase):
    def test_phases(self):
        for ids in ((7,), (31,1), (31,7), (31,33,7), (31,33,35)):
            result = read(transition_wire(ids))
            self.assertEqual(len(result["transition"]["rows"]),4 if len(ids)>1 else 0)

    def test_later_bypass(self):
        raw = transition_wire().replace("kind=0,l=0,e=3,", "kind=0,l=0,e=4,")
        for base in (16194584,16205486):
            raw = raw.replace(f"lba={base+3*448},", f"lba={base+4*448},")
        with self.assertRaisesRegex(ValueError, "bypass transition identity"):
            read(raw)

    def test_negative(self):
        raw = transition_wire()
        for a,b in (("issue=308,", "issue=312,"), ("fold=125", "fold=0"),
                    ("tail=14,", "tail=99,"), ("epoch=1,", "epoch=2,"),
                    ("sd=0,pi=65536", "sd=1,pi=65536"), ("peak=2","peak=1"),
                    ("overlap=1,join=308", "overlap=0,join=308"), ("seq=101,", "seq=100,"),
                    ("slot0=307,slot1=1", "slot0=308,slot1=0"), ("hz=46875000","hz=10")):
            with self.subTest(a=a):
                self.assertIn(a,raw)
                with self.assertRaises(ValueError):
                    read(raw.replace(a,b,1))
