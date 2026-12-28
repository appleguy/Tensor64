"""Generate legal, byte-checked PI/SD replays for the Image C chip bench.

The N64 consumer issues reads using *observed* HEAD only. No internal event is
a scheduler input. Card data and issue pacing are synthetic unless indicated.
"""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import NamedTuple

from ..pi_cuts import pi_cuts
from ..v6_consumer_pack import GATE, PI_PAGE_BYTES, SECTOR, rank_plan, scratch_jobs, slots


class Write(NamedTuple):
    cart: int
    sectors: int
    lba: int


class Read(NamedTuple):
    cart: int
    size: int
    need: int
    source: int
    delay: int = 0
    slot: int = -1
    band: int = -1


@dataclass(frozen=True)
class Plan:
    name: str
    writes: tuple
    reads: tuple
    pause: int = 1000   # extra 100 MHz ticks after an unsuccessful PI status read
    phase: int = 0      # core cycles before the TAIL write
    serial: int = 0
    negative: int = 0

    def check(self):
        spans = []
        if len(self.writes) > 63 or len(self.reads) > 1024 or not (self.reads or self.writes):
            raise ValueError("invalid plan size")
        for j, (a, sectors, lba) in enumerate(self.writes, 1):
            end = a + SECTOR*sectors
            if a < 0 or end > (1 << 26) or a % SECTOR or not 1 <= sectors <= 256 or lba < 0:
                raise ValueError(("bad descriptor", j))
            if any(lo < end and a < hi for lo, hi, *_ in spans):
                raise ValueError(("overlapping destination", j))
            spans.append((a, end, lba*SECTOR, j))
        for r in self.reads:
            if (r.size <= 0 or (r.cart | r.size | r.source) & 7 or r.cart < 0 or
                    r.cart+r.size > (1 << 26) or not 0 <= r.need <= len(spans)):
                raise ValueError(("invalid PI geometry", r))
            if not self.negative and r.cart % PI_PAGE_BYTES + r.size > PI_PAGE_BYTES:
                raise ValueError(("unsegmented PI page", r))
            covered = 0
            for lo, hi, base, j in spans:
                a, b = max(lo, r.cart), min(hi, r.cart+r.size)
                if b > a:
                    if r.need < j or r.source-r.cart != base-lo:
                        raise ValueError(("wrong source or premature read", r, j))
                    covered += b-a
            if covered != (r.size if r.need else 0):
                raise ValueError(("invalid ownership", r))
        return self

    def manifest(self):
        self.check()
        header = (len(self.writes), len(self.reads), self.pause, self.phase, self.serial, self.negative)
        lines = [header, *self.writes, *(r[:5] for r in self.reads)]
        return "".join(" ".join(map(str, line)) + "\n" for line in lines)


def prefix(plan, first, stop, *, fill=False):
    width, starts = slots(plan)
    assert 0 <= first < stop <= len(starts) and width*SECTOR == 2*GATE
    writes, reads = [], []
    for slot in range(first, stop):
        a = starts[slot]
        sector = 7000 + slot*width
        if fill:
            writes.append(Write(a, width, sector))
        for band, (_, pieces) in enumerate(rank_plan(288, width, (a,))[:2]):
            for address, size, _, source in pieces:
                reads.append(Read(address, size, len(writes), sector*SECTOR+source, 0, slot, band))
    kind = "fill" if fill else "resident"
    return Plan(f"{kind}_{plan}_{first}_{stop}", tuple(writes), tuple(reads))


def seam_control():
    # Deliberately violate the documented page split at slot 125, band 1.
    w, addresses = slots("stable213")
    address = addresses[125] + GATE
    assert PI_PAGE_BYTES - address % PI_PAGE_BYTES == 256
    return Plan("unsplit125", (), (Read(address, GATE, 0, (7000+125*w)*SECTOR+GATE, 0, 125, 1),),
                negative=1)


def rank(down, slot, *, phase=0, pause=1000, serial=0, rank_index=0, release="logical"):
    width, addresses = slots("stable213")
    hot = () if slot < 0 else (addresses[slot],)
    policy = dict(rank=rank_index, release=release)
    jobs = tuple(Write(a, count, 7000+s)
                 for a, s, count in scratch_jobs(down, width, len(hot), **policy))
    pieces = tuple(Read(a, size, need, 7000*SECTOR+x, 0, slot, band)
                   for band, (need, parts) in enumerate(rank_plan(down, width, hot, **policy))
                   for a, size, _, x in parts)
    kind = "q4" if down == 288 else "q6"
    label = "cold" if slot < 0 else f"s{slot}"
    suffix = "" if (rank_index, release) == (0, "logical") else f"_r{rank_index}_{release}"
    return Plan(f"{kind}_{label}_p{phase}_w{pause}_s{serial}{suffix}", jobs, pieces, pause, phase, serial)


def recorded_joint(data, chunk):
    """Follow the validated physical run's PI bytes, order and two SD windows."""
    candidates = [x for x in data["cases"] if x["arm"] == f"j{chunk//1024}"]
    if len(candidates) != 2 or any(not x["check"]["ok"] for x in candidates):
        raise ValueError("expected both physical joint controls")
    requests = [tuple((p["cart"]-0x10000000, p["bytes"]) for p in x["pi"]) for x in candidates]
    if requests[0] != requests[1] or sum(n for _, n in requests[0]) != 4*1024*1024:
        raise ValueError("inconsistent physical PI geometry")
    jobs = tuple(Write(win["cart"]+k*SECTOR, 256, win["lba"]+k) for win in data["windows"]
                 for k in range(0, win["sectors"], 256))
    assert len(jobs) == 16
    reads = tuple(Read(a, n, 0, a, band=i) for i, (a, n) in enumerate(requests[0]))
    return Plan(f"joint{chunk//1024}", jobs, reads, 5000)


def legacy():
    """Exact issued lengths and larger piece first from sc64_tail/mixed.svh.

    This is an address-service stress. It omits compute and host timing.
    """
    jobs, reads = [], []
    total = 0
    for i in range(3):
        for n in [102] + [256]*8 + [230, 68]:
            jobs.append(Write(0x02000000 + i*0x140000 + (total % 2448)*SECTOR, n, 7000+total%4896))
            total += n
    for i in range(64):
        pieces = list(pi_cuts(0x80000+i*104448, 104448, PI_PAGE_BYTES))
        for a, n in sorted(pieces, key=lambda part: -part[1]):
            reads.append(Read(a, n, 0, a, band=i))
    assert total == 3*2448 and len(reads) == 114
    return Plan("legacy2448", tuple(jobs), tuple(reads), 5000)


def cases(data):
    yield seam_control()
    yield prefix("stable213", 125, 126, fill=True)
    for down in (288, 420):
        for s in (69, 70, 83, 125, -1):
            yield rank(down, s)
        yield rank(down, 125, serial=1)
        for phase in (0, 373):
            for s in (69, 125):
                yield rank(down, s, phase=phase, pause=0)
    for plan in ("aligned62", "stable213"):
        count = len(slots(plan)[1])
        yield prefix(plan, 0, count)
        for start in range(0, count, 60):
            yield prefix(plan, start, min(start+60, count), fill=True)
    yield recorded_joint(data, 65536)
    yield recorded_joint(data, 16384)
    yield legacy()


def plans(data):
    result = {}
    for case in cases(data):
        if case.name in result:
            raise ValueError(case.name)
        result[case.name] = case.check()
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("comparison", type=Path)
    cli.add_argument("build", type=Path)
    args = cli.parse_args()
    for name, plan in plans(json.loads(args.comparison.read_text())).items():
        path = args.build / (name + ".plan")
        if not path.exists():
            with path.open("x") as out:
                out.write(plan.manifest())
        elif path.read_text() != plan.manifest():
            raise ValueError("refuse to overwrite a different plan")
        print(name, len(plan.writes), len(plan.reads))
