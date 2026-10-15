"""Independent scalar floor contract vs SOL5's unsigned-low 48-bit product."""
import random
import re
from pathlib import Path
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

def split_scale_accumulator(d,s):
    """48-bit accumulator model; VSAR reads limbs, ignoring clamped VD."""
    low=d&65535;high=d>>16;q=s>>9;r=(s&511)<<7
    mask=(1<<48)-1
    acc=((low*r)>>16)&mask                 # VMUDL unsigned * unsigned
    acc=(acc+high*r)&mask                  # VMADM signed * unsigned
    acc=(acc+low*q)&mask                   # VMADN unsigned * signed
    acc=(acc+(high*q<<16))&mask            # VMADH signed * signed
    return acc-(1<<48) if acc&(1<<47) else acc

class FixedProduct(unittest.TestCase):
    def test_rsp_compare_literals_fit_signed_immediate(self):
        # Both SLTI variants sign-extend their 16-bit immediate. An intended
        # positive threshold of 32768 must be materialized in a register.
        root=Path(__file__).resolve().parents[2]
        pattern=re.compile(r'^\s*sltiu?\s+[^,]+,\s*[^,]+,\s*(-?(?:0x[0-9a-f]+|[0-9]+))\b',re.I)
        for source in (root/'benchmarks/n64').glob('sol5_*/rsp*.S'):
            for lineno,line in enumerate(source.read_text().splitlines(),1):
                match=pattern.match(line)
                if match:
                    value=int(match.group(1),0)
                    self.assertTrue(-32768<=value<=32767,f'{source.name}:{lineno}: signed immediate {value}')

    def test_norm_28_bit_restoring_division(self):
        # Model 32-bit scalar shifts and one consumed source bit per cycle.
        # Checking both quotient and remainder matters for the later RNE tie.
        for denominator in [127,255,8191,16000,32767]:
            for magnitude in range(denominator+1):
                numerator=magnitude*8191;stream=numerator;q=rem=0
                for _ in range(28):
                    bit=(stream>>27)&1;stream=(stream<<1)&0xffffffff
                    rem=(rem<<1)|bit;q<<=1
                    if rem>=denominator:rem-=denominator;q|=1
                self.assertEqual((q,rem),divmod(numerator,denominator))

    def test_split_scale_all_low_words_and_full_signed_high_boundaries(self):
        for high in [-32768,-64,-1,0,1,63,32767]:
            for scale in [1,511,512,513,3503,32767]:
                for low in range(65536):
                    d=high*65536+low
                    self.assertEqual(split_scale_accumulator(d,scale),(d*scale)//512)

    def test_split_scale_all_q15_scales_at_dot_boundaries(self):
        for d in [-4193792,-65537,-1,0,65535,65536,4193792]:
            for scale in range(1,32768):
                got=split_scale_accumulator(d,scale)
                self.assertEqual(got,(d*scale)//512)
                self.assertLessEqual(abs(got),2147483647)

    def test_swiglu_full_product_arithmetic_shift(self):
        # Reconstruct the RSP's 48-bit limbs independently of the C quotient.
        rng=random.Random(0x5347)
        pairs=[(g,u) for g in [-16384,-16383,-1,0,1,16383,16384]
               for u in [-16384,-1,0,1,16384]]
        pairs += [(rng.randrange(-16384,16385),rng.randrange(-16384,16385)) for _ in range(10000)]
        for g,u in pairs:
            for sigmoid in [16384,16385,24575,32767]:
                p=g*u*sigmoid
                bits=p&((1<<48)-1)
                lo=bits&65535;mid=(bits>>16)&65535;hi=(bits>>32)&65535
                # VSAR ACC_LO after each multiply gives the modular half.
                qlo=((mid*2)&65535)|((lo*2)>>16)
                qhi=((hi*2)&65535)|((mid*2)>>16)
                q=qlo|(qhi<<16)
                if q&(1<<31):q-=1<<32
                self.assertEqual(q,p//32768)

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
