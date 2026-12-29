"""Compile the admitted tied head into a compact affine descriptor table."""
from dataclasses import dataclass
from pathlib import Path
import re
import sys

from mixed_build import deployed_lookup
from planned_resident_build import PACKED_LBA, PACKED_SECTORS


@dataclass(frozen=True)
class Packet:
    row: int
    sector: int
    valid: int
    padded: int
    rows: int

    @property
    def cart(self):
        return 0x10800800 + (self.sector-1505)*512


def admitted():
    pattern = r"^\{(\d+)u,(\d+)u,(\d+)u,(\d+)u,768u,(\d+)u,2u\},"
    packets = [Packet(*map(int,row)) for row in re.findall(pattern, deployed_lookup(), re.M)
               if int(row[0]) < 32000]
    validate(packets)
    return packets


def validate(packets):
    row, sector = 0, 1505
    for p in packets:
        if (p.row != row or p.sector != sector or p.rows != min(104,32000-row)
                or p.valid != p.rows*630 or not 0 < p.valid <= p.padded <= 65536
                or p.padded != (p.valid+511)//512*512):
            raise ValueError("unexpected head packet")
        row += p.rows
        sector += p.padded//512
    if row != 32000 or sector > PACKED_SECTORS or packets[-1].cart+packets[-1].padded != 0x11b3ba00:
        raise ValueError("incomplete head span")


def render(packets):
    validate(packets)
    first, last = packets[0], packets[-1]
    lines = ["/* Only for a complete acknowledged resident head. */",
             f"enum {{ HP_COUNT = {len(packets)} }};"]
    fields = dict(next="i + 1u", slot="i & 1u",
                  sectors=f"i == HP_COUNT-1u ? {last.padded//512}u : {first.padded//512}u",
                  valid=f"i == HP_COUNT-1u ? {last.valid}u : {first.valid}u",
                  cart=f"{first.cart:#x}u + i * {first.padded}u",
                  lba=f"{PACKED_LBA+first.sector}u + i * {first.padded//512}u",
                  first=f"i * {first.rows}u", row=f"i * {first.rows}u",
                  rows=f"i == HP_COUNT-1u ? {last.rows}u : {first.rows}u")
    for name, expr in fields.items():
        invalid = "HP_COUNT" if name == "next" else "0u"
        lines.extend([f"static inline unsigned hp_{name}(unsigned i)", "{",
                      f"    return i < HP_COUNT ? ({expr}) : {invalid};", "}"])
    lines.append("/* Author · packed-executor · Codex GPT-6.3 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79 */")
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(render(admitted()))

# Author · packed-executor · Codex GPT-6.3 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
