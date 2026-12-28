from itertools import pairwise
from random import Random
from struct import unpack
import unittest

from . import v6_consumer_pack as p


def test_complete_band_release_uses_the_same_physical_ends_for_claims_and_head():
    from bisect import bisect_left
    from itertools import pairwise

    for down in (288,420):
        ends=p.offsets(down)
        for depth in range(5):
            depths=(depth,)*4
            old_starts, old=p.release_plan(down,111,depths)
            starts, new=p.release_plan(down,111,depths,release="d-complete")
            assert starts == old_starts
            assert new[:-1] == old[:-1]
            assert new[-1].fence == old[-1].fence
            assert tuple(c.offset+c.size for c in new[-1].claims) == tuple(ends[b] for b in (18,22,26,28))
            for policy in p.RELEASE_MODES:
                for rank in range(4):
                    edges, _=p.demand_edges(down,111,depth,rank,policy)
                    assert len(edges) == 11-depth
                    assert all(0 < b-a <= 256 for a,b in pairwise(edges))
                    assert edges[-1]*512 == ends[-1]
                    hot=tuple(0x2540000+i*0x20000 for i in range(depth))
                    pieces=p.rank_plan(down,111,hot,rank=rank,release=policy)
                    for end,(head,_) in zip(ends[1:],pieces,strict=True):
                        assert head >= bisect_left(edges,(end+511)//512)


class CodecTest(unittest.TestCase):
    def test_native_lane_roundtrip_and_known_endian(self):
        rng = Random(5249)
        for kind, size in p.NATIVE.items():
            rows = [rng.randbytes(size) for _ in range(8)]
            tile = p.encode_tile(kind, rows)
            self.assertEqual(len(tile), p.PACKET[kind])
            self.assertEqual([p.unpack_lane(kind,tile,i) for i in range(8)], rows)
        q4 = bytearray(144)
        q4[:4] = bytes.fromhex("01234567")
        q4[16:18] = bytes.fromhex("1a2b")
        q4[4:6] = bytes.fromhex("2132")
        q4[8:10] = bytes.fromhex("192a")
        packet = p.encode_tile("q4", [q4]*8)
        self.assertEqual(packet[:8], b"\xba"*8)
        self.assertEqual(packet[128:136], b"\x21"*8)
        self.assertEqual(packet[1024:1032], b"\x21"*8)
        self.assertEqual(packet[1088:1096], b"\x19"*8)
        self.assertEqual(packet[1152:1184], bytes.fromhex("2301")*8+bytes.fromhex("6745")*8)
        q6 = bytearray(210)
        q6[0:4] = bytes.fromhex("01020304")
        q6[128:132] = bytes.fromhex("00010203")
        q6[192] = 0x80
        q6[208:210] = bytes.fromhex("1234")
        packet = p.encode_tile("q6", [q6]*8)
        self.assertEqual(packet[:24], b"\x21"*8+b"\x43"*8+b"\xe4"*8)
        self.assertEqual(packet[1536:1544], b"\x80"*8)
        self.assertEqual(packet[1664:], bytes.fromhex("3412")*8)

    def test_activation_pair_min_and_signed_correction(self):
        x = [-128,127,-32,17]*64
        pair = unpack(">264h",p.activation_packet("q4",x))
        signed = unpack(">256b16h",p.activation_packet("q6",x))
        self.assertEqual(signed[:256],tuple(x))
        for g in range(8):
            act = x[32*g:32*(g+1)]
            code = [(7+i*5+g)%16 for i in range(32)]
            dot = 0
            for j in range(0,32,2):
                k = g*32+j//16*16+(j//2)%8
                low,high = code[j:j+2]
                dot += low*pair[k+8] + (low + 16*high)*pair[k]
            self.assertEqual(dot,16*sum(a*b for a,b in zip(act,code)))
            self.assertEqual(pair[256+g],sum(act))
            self.assertEqual(11*(dot//16)-13*pair[256+g],
                             sum((11*w-13)*a for w,a in zip(code,act)))
        for g in range(16):
            act = x[16*g:16*(g+1)]
            code = [(g+13*i)%64 for i in range(16)]
            self.assertEqual(sum(w*a for w,a in zip(code,act))+8*signed[256+g],
                             sum((w-32)*a for w,a in zip(code,act)))

    def test_tied_head_and_gup_scatter(self):
        rng = Random(176)
        native = rng.randbytes(128*3*210)
        head = p.encode_band("head6",native)
        self.assertEqual(len(head),80640)
        for row in (0,7,8,63,64,127,128,31999):
            rel = row//128*p.HEAD
            chunks = [head[a-rel:a-rel+1680] for a in p.embedding_tiles(row)]
            i = row%128*630
            self.assertEqual(p.embedding_native_row(row,chunks),native[i:i+630])
        g,u = (rng.randbytes(64*3*144) for _ in range(2))
        packed = p.encode_band("gate4",g)+p.encode_band("up4",u)
        gp = ((0,8192,0,0),(8192,p.GATE-8192,8192,8192))
        up = ((p.GATE,p.GATE,0,p.GATE),)
        joined = bytearray(2*p.GATE)
        for addr,n,dst,_ in p.gup_pi(gp,up):
            joined[dst:dst+n] = packed[addr:addr+n]
        self.assertEqual(joined,p.encode_gup(g,u))
        self.assertEqual(sum(n for _,n in p.head_pi(0x100000,249)),p.HEAD)
        gathers = p.embedding_pi(p.PI_PAGE_BYTES-8,0)
        self.assertEqual(tuple(sum(n for _,n in g) for g in gathers),(1680,)*3)
        self.assertEqual(gathers[0],((p.PI_PAGE_BYTES-8,8),(p.PI_PAGE_BYTES,1672)))


class GeometryTest(unittest.TestCase):
    def test_depth_frontiers_cover_and_keep_whole_band_gates(self):
        for down, end in ((288,1332),(420,1518)):
            for mode in ("logical","bands"):
                for depth in range(5):
                    hot = tuple(p.SLATE[:depth])
                    boundaries = p.cold(down,111,depth,mode)
                    self.assertEqual(boundaries[0],p.warm(111,mode)[depth])
                    self.assertEqual(boundaries[-1],end)
                    self.assertEqual(len(boundaries),11-depth)
                    self.assertTrue(all(0<b-a<=256 for a,b in pairwise(boundaries)))
                    plan = p.rank_plan(down,111,hot,mode=mode)
                    for (head, parts),(start,stop) in zip(plan,pairwise(p.offsets(down)),strict=True):
                        self.assertLessEqual(stop,boundaries[head]*512)
                        cursor = start
                        for addr,n,dst,logical in parts:
                            self.assertEqual((dst,logical),(cursor-start,cursor))
                            self.assertEqual((addr|n|dst)&7,0)
                            self.assertEqual(addr//131072,(addr+n-1)//131072)
                            cursor += n
                        self.assertEqual(cursor,stop)
            self.assertEqual(p.cold(down,111,0)[6],775)

    def test_leases_and_slot_capacity(self):
        first = range(*p.ORIGINAL, p.PI_PAGE_BYTES)
        for name, extra, keep, crossings in (
            ("aligned62",62,69,0),("dense213",213,63,67),("stable213",213,69,61)
        ):
            w, slots = p.slots(name)
            self.assertEqual((w,len(slots)),(111,69+extra))
            self.assertEqual(sum(a==b for a,b in zip(first,slots)),keep)
            self.assertTrue(all(a+w*512<=b for a,b in pairwise(sorted(slots))))
            extent = p.STABLE_EXTENT if name == "stable213" else p.EXTENT
            self.assertTrue(all(any(lo<=a<a+w*512<=hi for lo,hi in (p.ORIGINAL,extent))
                                for a in slots))
            self.assertEqual(sum((a%131072)+w*512>131072 for a in slots),crossings)
            for addr in slots:
                bands = p.pi_bands(420,w,(addr,))[:2]
                self.assertEqual(sum(len(b) for b in bands),2+int(addr%131072+w*512>131072))
                self.assertEqual(sum(n for b in bands for _,n,_,_ in b),w*512)
        with self.assertRaises(ValueError):
            p.pi_bands(420,111,(p.SCRATCH,))
        starts, releases=p.release_plan(420,111,(0,1,2,4))
        self.assertEqual(starts,(0,10,19,27,33))
        self.assertEqual(len(releases),7)
        self.assertEqual(releases[1].head,6)
        self.assertEqual(releases[1].fence,((0,775*512),))
        self.assertEqual(releases[2].fence,((0,1518*512),))
        self.assertEqual(max(a+n*512 for a,_,n in p.scratch_jobs(420,111,0)),p.SCRATCH+1518*512)

    def test_expert_directory(self):
        formats=(420,288,288,420,288,288,420,288,288,420,420,420)
        bases=p.expert_directory(formats,19)
        self.assertEqual(len(bases),289)
        self.assertEqual(bases[-1],19+410400)
        self.assertEqual(bases[24],19+24*1518)


if __name__ == "__main__":
    unittest.main()
