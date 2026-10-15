"""Independent scalar floor contract vs SOL5's unsigned-low 48-bit product."""
import random
import unittest

def split_product(d,s):
    # Model VMUDN(u16 low,s16 scale), then VMADH(s16 high,scale).
    low=d&65535
    high=(d>>16)&65535
    high=high-65536 if high&32768 else high
    acc=(low*s+(high*s<<16))&((1<<48)-1)
    lo=acc&65535;mid=(acc>>16)&65535;hi=(acc>>32)&65535
    outlo=((mid*128)&65535)|((lo*128)>>16)
    outhi=((hi*128)&65535)|((mid*128)>>16)
    out=outlo|(outhi<<16)
    return out-(1<<32) if out&(1<<31) else out

class FixedProduct(unittest.TestCase):
    def test_all_low_words_and_signed_high_boundaries(self):
        for high in [-64,-1,0,1,63]:
            for s in [1,255,5616,32767]:
                for low in range(65536):
                    d=high*65536+low
                    self.assertEqual(split_product(d,s),(d*s)//512)

    def test_centered_int4_tile_dots_and_accumulation(self):
        rng=random.Random(0x645)
        for _ in range(300):
            total=ref=0
            for _ in range(64):
                a=[rng.randrange(-8191,8192) for _ in range(64)]
                w=[rng.randrange(16) for _ in range(64)]
                centered=sum(x*y for x,y in zip(a,w))-8*sum(a)
                independent=sum(x*(y-8) for x,y in zip(a,w))
                self.assertEqual(centered,independent)
                scale=rng.randrange(1,5617)
                total+=split_product(centered,scale)
                ref+=(independent*scale)//512
            self.assertEqual(total,ref)
            self.assertLessEqual(abs(total),2147483647)

if __name__=='__main__':unittest.main()
