"""Build a conditional, immutable cart layout from the native callback metadata."""
from dataclasses import asdict, dataclass
import argparse
import json
from pathlib import Path

from codesign.event_sim.v8_sd_answer import BYTES, VOCAB, model_layout, projection
from codesign.event_sim.v8_sd_profile import callbacks, guest_arm, stages, verify_census

PAGE = 0x20000
SECTOR = 512
CART = 0x10000000
GRANT = (0x00800000, 0x03800000)
SCRATCH = (0x02000000, 0x02020000)
# Disjoint cart-offset ranges. These do not grant any of the remaining space.
RESERVED = (
    (0, 0x60000, "sealed .350 program"),
    (0x60000, GRANT[0], "other program/workspace allowance"),
    (0x03800000, 0x03bc0000, "USB workspace"),
    (0x03bc0000, 0x03fe0000, "USB workspace and optional 64DD IPL alias"),
    (0x03fe0000, 0x04000000, "save/ROM shadow and USB workspace"),
)
SHAPES = {"q": (768, 432), "k": (256, 432), "v": (256, 816), "o": (768, 432)}


@dataclass(frozen=True)
class Pin:
    item: str
    file_sector: int
    sectors: int
    offset: int


def native_requests():
    _, head, layers = model_layout()
    yield from projection("prefill", "head", head, VOCAB, 630, 128*630)
    for _, layer in layers:
        for item, (rows, stride) in SHAPES.items():
            yield from projection("prefill", item, layer[item], rows, stride)


def build():
    # Keep the original scratch pair. First-fit the open tails in donor order.
    tails = [(p, p + PAGE) for p in range(*GRANT, PAGE) if p not in SCRATCH]
    pins = []
    for row in callbacks(native_requests()):
        size = row.sectors * SECTOR
        if guest_arm(row) != "fast":
            raise ValueError("resident projection requires an original direct callback")
        for i, (start, end) in enumerate(tails):
            if size <= end - start:
                pins.append(Pin(row.item, row.file_sector, row.sectors, start))
                tails[i] = start + size, end
                break
        else:
            raise ValueError("insufficient granted pages")
    keys = {(p.file_sector, p.sectors) for p in pins}
    if len(pins) != len(keys):
        raise ValueError("duplicate pin key")
    return sorted(pins, key=lambda p: (p.file_sector, p.sectors))


def audit(pins, identity):
    a, _, tape, routes, *_ = json.loads(identity.read_text())["inputs"]
    census = json.loads(Path(a).read_text())
    rows = list(callbacks(stages(Path(tape).read_text(), Path(routes).read_text(),
                                 "b18", census["vocabulary"])))
    verify_census(census, rows)
    keys = {(p.file_sector, p.sectors): p.item for p in pins}
    cold = {(r.file_sector, r.sectors): r.item for r in rows if r.phase == "prefill"
            and r.item in ("head", *SHAPES) and guest_arm(r) == "fast"}
    if keys != cold:
        raise ValueError("archived b18 prefill keys disagree")
    seen = set()
    phase = {}
    for r in rows:
        key = r.file_sector, r.sectors
        if guest_arm(r) != "fast" or keys.get(key) != r.item:
            continue
        s = phase.setdefault(r.phase, dict(fills=0, hits=0, avoided_sd_B=0, kept_pi_B=0))
        hit = key in seen
        s["hits" if hit else "fills"] += 1
        s["avoided_sd_B"] += hit * r.sectors * SECTOR
        s["kept_pi_B"] += r.sectors * SECTOR
        seen.add(key)
    return phase


def report(pins, identity):
    used = {p.offset // PAGE for p in pins}
    span = sum(p.sectors * SECTOR for p in pins)
    free_pages = (GRANT[1] - GRANT[0]) // PAGE - len(SCRATCH) - len(used)
    return dict(conditional_grant=GRANT, scratch=SCRATCH, page_B=PAGE, file_B=BYTES,
                reservations=RESERVED, manifest=[asdict(p) for p in pins],
                resident_B=span, resident_pages=len(used),
                resident_page_gap_B=len(used)*PAGE-span, wholly_free_B=free_pages*PAGE,
                phase=audit(pins, identity))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("identity", type=Path, help="archived .348 tracking-identity.json")
    print(json.dumps(report(build(), parser.parse_args().identity), indent=2))
