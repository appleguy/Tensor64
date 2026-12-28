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
    matched_bytes: tuple = ()

    def __post_init__(self):
        if len(self.idle)!=BANDS*TOP or len(self.busy_delta)!=BANDS*TOP:
            raise ValueError('need one idle and signed contention price per band')
        if any(type(x)!=int or x<=0 for x in self.idle):
            raise ValueError('idle work must be positive integer Count')
        if any(type(d)!=int or w+d<=0 for w,d in zip(self.idle,self.busy_delta,strict=True)):
            raise ValueError('active work must be positive integer Count')
        if self.matched_bytes and len(self.matched_bytes)!=BANDS*TOP:
            raise ValueError('need one matched byte size per band')

    def __call__(self,clock,down):
        if down not in (288,420):
            raise ValueError('unknown packed down geometry')
        return PricedClock(clock,self.idle,self.busy_delta,self.matched_bytes)


class PricedClock:
    def __init__(self,base,idle,delta,matched):
        self.base=base
        self.consume=idle
        self.delta=delta
        self.matched=matched

    def __getattr__(self,name):
        return getattr(self.base,name)

    def carry(self,band,n):
        start,lead,_,join=self.base.carry(band,n)
        return start,lead,self.consume[band]+(self.delta[band] if not self.matched or self.matched[band]==n else 0),join


@dataclass(frozen=True)
class ByDown:
    """Select Q4 or Q6 down prices without changing the underlying layout."""
    q4: Consumer
    q6: Consumer

    def __call__(self,clock,down):
        if down==288:
            return self.q4(clock,down)
        if down==420:
            return self.q6(clock,down)
        raise ValueError('unknown packed down geometry')
