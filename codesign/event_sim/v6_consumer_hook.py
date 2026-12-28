"""Explicit per-band consumer prices for a frozen expert replay.

The caller owns decomposition of a measured multi-band fixture. DMA and
setup already in an idle bracket must never be charged a second time.
"""
from dataclasses import dataclass
from .v6_schedule import BANDS, TOP


@dataclass(frozen=True)
class Consumer:
    idle: tuple
    busy_delta: tuple

    def __post_init__(self):
        if len(self.idle)!=BANDS*TOP or len(self.busy_delta)!=BANDS*TOP:
            raise ValueError('need one idle and signed contention price per band')
        if any(type(x)!=int or x<=0 for x in self.idle):
            raise ValueError('idle work must be positive integer Count')
        if any(type(d)!=int or w+d<=0 for w,d in zip(self.idle,self.busy_delta,strict=True)):
            raise ValueError('active work must be positive integer Count')

    def __call__(self,clock,down):
        if down not in (288,420):
            raise ValueError('unknown packed down geometry')
        return PricedClock(clock,self.idle,self.busy_delta)


class PricedClock:
    def __init__(self,base,idle,delta):
        self.base=base
        self.consume=idle
        self.delta=delta

    def __getattr__(self,name):
        return getattr(self.base,name)

    def carry(self,band,n):
        start,lead,_,join=self.base.carry(band,n)
        return start,lead,self.consume[band]+self.delta[band],join
