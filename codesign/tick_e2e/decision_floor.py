"""Lower-bound elapsed time from exclusive resources and proven serial epochs."""
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable, Mapping


@dataclass(frozen=True)
class EpochDemand:
    """Resource work inside one fenced interval, with an optional proven chain."""
    name: str
    work: Mapping[str, int]
    chain: Fraction = Fraction(0)


@dataclass(frozen=True)
class EpochFloor:
    name: str
    services: Mapping[str, Fraction]
    chain: Fraction

    @property
    def elapsed(self) -> Fraction:
        return max(self.chain, max(self.services.values(), default=Fraction(0)))


def decision_floor(
    epochs: Iterable[EpochDemand], rates: Mapping[str, Fraction]
) -> tuple[Fraction, tuple[EpochFloor, ...]]:
    """Return total and per-epoch floors in the time unit used by the rates.

    Rates are upper service rates in work units per time unit. Each resource
    key must represent a capacity limit on the sum of that epoch's work.
    Epochs must be disjoint in time. Within an epoch, assume all resources
    can overlap completely, subject to any caller-proven chain.
    """
    floors = []
    for epoch in epochs:
        if epoch.chain < 0:
            raise ValueError(f"{epoch.name} has a negative chain")
        services = {}
        for resource, work in epoch.work.items():
            if work < 0:
                raise ValueError(f"{epoch.name} has negative {resource} work")
            if not work:
                continue
            rate = rates.get(resource)
            if rate is None or rate <= 0:
                raise ValueError(f"{resource} requires a positive upper rate")
            services[resource] = Fraction(work) / rate
        floors.append(EpochFloor(epoch.name, services, epoch.chain))
    return sum((epoch.elapsed for epoch in floors), Fraction(0)), tuple(floors)
