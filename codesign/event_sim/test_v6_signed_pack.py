"""Validate the Q6 signed trailer independently of the V6C SP byte planes."""
from random import Random
from struct import pack, unpack
import unittest

from . import v6_consumer_pack as old, v6_signed_pack as q6, v6_tied as tied
from .v6_packed_experts import CART


def blocks(n):
    rnd = Random(317184)
    bits = (0, 1, 0x8001, 0x03ff, 0x8400, 0x0400, 0x17ff, 0x9800)
    return [rnd.randbytes(208)+pack("<H",bits[i%8]) for i in range(n)]


class SignedPack(unittest.TestCase):
    def test_all_half_words(self):
        for bits in range(65536):
            x = unpack("<e",pack("<H",bits))[0] * 2**24
            if bits != 0x8000 and -32768 <= x <= 32767:
                self.assertEqual(q6.units(bits),x)
            else:
                with self.assertRaises(ValueError):
                    q6.units(bits)

    def test_exact_trailer_and_sp_dma(self):
        native = blocks(8)
        tile = q6.encode_tile(native)
        payload,offset = old.KERNEL["q6"][:2]
        self.assertEqual((payload,offset,len(tile)),(1664,1664,1680))
        self.assertEqual(tile[:payload],old.encode_tile("q6",native)[:payload])
        self.assertEqual(tile[offset:],pack(">8h",0,1,-1,1023,-1024,1024,32752,-32768))
        self.assertEqual([q6.unpack_lane(tile,i) for i in range(8)],native)
        with self.assertRaises(ValueError):
            q6.unpack_lane(tile[:-2]+pack(">h",32767),7)
        with self.assertRaises(ValueError):
            q6.encode_tile([bytes(208)+b"\x00\x80"]*8)

    def test_two_page_pairs_and_short_tail(self):
        vocab = 488
        base = CART["head"][0]
        src = b"".join(blocks(vocab*3))
        table = {}
        for i,(addr,n) in enumerate(tied.layout(base,vocab)):
            start = i*104*630
            band = q6.encode_band(src[start:start+630*n],n,3)
            table.update((addr+t,band[t:t+1680]) for t in range(0,len(band),1680))
        self.assertEqual(max(table)+1680,base+2*tied.PAGE+72*630)
        self.assertEqual(tied.gather(base,207,vocab)[-1][0]+1680,base+tied.PAGE-32)
        self.assertEqual(tied.gather(base,208,vocab)[0][0],base+tied.PAGE)
        for token in (0,7,8,103,104,207,208,415,416,487):
            tiles = [table[a] for a,_ in tied.gather(base,token,vocab)]
            self.assertEqual(q6.embedding_native_row(token,tiles),src[token*630:(token+1)*630])

    def test_down_seams_and_first_last_tiles(self):
        native = blocks(128)
        encoded = q6.encode_band(b"".join(native),64,2)
        splits = []
        for row in old.pi_bands(420,111,())[16:]:
            if len(row)==1:
                continue
            (a,n,_,_), (b,m,at,_) = row
            self.assertEqual((a+n,b%tied.PAGE,at,m+n),(b,0,n,len(encoded)))
            splits.append(divmod(n,1680))
            joined = encoded[:n]+encoded[at:at+m]
            for i in (0,n//1680,15):
                tile = joined[1680*i:1680*(i+1)]
                for lane in range(8):
                    k = (i%8*8+lane)*2+i//8
                    self.assertEqual(q6.unpack_lane(tile,lane),native[k])
        self.assertEqual(splits,[(9,752),(7,784)])

    def test_invalid_geometry(self):
        for n,s in ((7,3),(0,2),(8,1),(8,4)):
            with self.assertRaises(ValueError):
                q6.encode_band(bytes(n*s*210),n,s)
        with self.assertRaises(ValueError):
            q6.encode_band(bytes(5039),8,3)
        with self.assertRaises(ValueError):
            q6.embedding_native_row(32000,[bytes(1680)]*3)
        with self.assertRaises(ValueError):
            q6.embedding_native_row(3,[bytes(1680)]*2)


# Author · paired_capture · Codex GPT-6 · 01a2bb5d-14c9-7f92-932d-752994d74ae0 · trial-dlq.12.45.23.2
