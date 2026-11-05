"""Seeded 2048-MAC tiles, guarded DMEM and independent scalar packing oracle."""
import random
from dataclasses import dataclass
if __package__:
    from .target import ACT, WEIGHT, OUT, SUM, SCALES, CONST
else:
    from target import ACT, WEIGHT, OUT, SUM, SCALES, CONST


def planar(values):
    return b''.join(b''.join((x & 65535).to_bytes(2,'big') for x in values[g:g+8])+
                    b''.join((x >> 16 & 65535).to_bytes(2,'big') for x in values[g:g+8]) for g in range(0,32,8))


def reference(weights,act,scales):
    values = []
    for row in range(32):
        dot = 0
        for col,x in enumerate(act):
            off = (row//8)*256+(col//4)*16+(row%8)*2
            code = (int.from_bytes(weights[off:off+2],'big') >> (4*(col%4)) & 15)-8
            dot += code*x
        values.append(dot*scales[row//8]//512)
    return tuple(values)


def pack_codes(fn):
    b = bytearray(1024)
    for row in range(32):
        for col in range(0,64,4):
            word = sum((fn(row,col+k)+8) << (4*k) for k in range(4))
            off = row//8*256+col//4*16+row%8*2
            b[off:off+2] = word.to_bytes(2,'big')
    return bytes(b)


@dataclass
class Tile:
    label: str
    weights: bytes
    act: list
    scales: list
    prior: list
    guard: bytes

    def initial(self,name):
        d = bytearray(self.guard)
        d[ACT:ACT+128] = b''.join((x & 65535).to_bytes(2,'big') for x in self.act)
        d[WEIGHT:WEIGHT+1024] = self.weights
        d[SCALES:SCALES+8] = b''.join(x.to_bytes(2,'big') for x in self.scales)
        d[0x290:0x294] = (sum(self.act)*8 & 0xffffffff).to_bytes(4,'big')
        constants = [15]*8+[4096]*8+[256]*8+[16]*8+[1,-1,16384,64,128,0,0,0]
        d[CONST:CONST+80] = b''.join((x&65535).to_bytes(2,'big') for x in constants)
        d[OUT:OUT+128] = planar(self.prior) if name=='batch' else bytes([0xa5])*128
        if name!='batch': d[SUM:SUM+128] = planar(self.prior)
        return bytes(d)

    def expected(self,name,values=None):
        values = reference(self.weights,self.act,self.scales) if values is None else values
        final = [x+y for x,y in zip(values,self.prior)]
        if any(not -(1<<31)<=x<1<<31 for x in final): raise ValueError('tile exceeds signed32 output ABI')
        d = bytearray(self.initial(name)); d[OUT:OUT+128] = planar(final)
        return bytes(d)


def tiles(seed=1996,count=10000):
    rng = random.Random(seed)
    guard = bytes(rng.getrandbits(8) for _ in range(4096))
    adversarial = []
    for code in (-8,0,7):
        for x in (-8191,-512,-1,0,1,511,8191):
            for scales in ([0,1,511,512],[513,16383,16384,32767]):
                adversarial.append((f'extreme-w{code}-x{x}-s{scales[0]}',pack_codes(lambda r,c,k=code:k),[x]*64,scales,[0]*32))
    for phase in (0,1):
        adversarial.append((f'alternating-{phase}',pack_codes(lambda r,c: 7 if (r+c+phase)%2 else -8),
                            [8191 if (c+phase)%2 else -8191 for c in range(64)],[1,511,512,32767],[(-1)**r*65535 for r in range(32)]))
    # VMADH destination clamps around signed16 while ACC must retain the dot;
    # Q6 floor edges straddle multiples of 512, including negative products.
    for edge in (-32769,-32768,-32767,-513,-512,-511,-1,0,1,511,512,513,32766,32767,32768):
        act = [0]*64
        remaining = abs(edge)
        for j in range(64):
            x = min(8191,remaining); act[j] = x if edge>=0 else -x; remaining-=x
        adversarial.append((f'clamp-floor-{edge}',pack_codes(lambda r,c:1),act,[1,511,512,32767],[0]*32))
    for item in adversarial: yield Tile(*item,guard)
    for index in range(count):
        act = [rng.randint(-8191,8191) for _ in range(64)]
        scales = [rng.randrange(32768) for _ in range(4)]
        weights = bytes(rng.getrandbits(8) for _ in range(1024))
        prior = [rng.randint(-(1<<27),1<<27) for _ in range(32)]
        yield Tile(f'random-{index}',weights,act,scales,prior,guard)
