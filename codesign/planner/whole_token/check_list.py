"""Refuse a playable list (whole_reply.py --traffic) that could go wrong at some speed.

check_list.py LIST [--kernels FILE]       FILE: kernel names the guest has, one a line or a JSON object's keys

No times are used. Card reads, moves and works each run in order, and a line also waits for the lines it names.
From that alone the check knows which lines have certainly finished when another starts, and refuses:
  - cartridge or RDRAM space filled again before its last reader has certainly finished;
  - a line that reads bytes its named source did not fill;
  - a card read into RDRAM, or a move that does not go from the cartridge to RDRAM;
  - a wait for a line that is not there, and lines that wait on each other in a ring;
  - a kernel the guest does not have, when the names are given.
Not checked: state that kernels keep in RDRAM, and whether blocks at home in RDRAM or the cartridge were loaded.
"""
import argparse
import json
from pathlib import Path

from geometry import CARTRIDGE, RDRAM
from play_list import parse

KINDS = "card", "move", "work"


def read(text):
    """{kind: [line]} with needs as {kind: number}, and the problems of numbering and missing lines."""
    rows, wrong = {}, []
    for kind, found in parse(text).items():
        rows[kind] = []
        for place, (_, number, word) in enumerate(found):
            if number != place:
                wrong.append(f"{word[0]} {number}: expected number {place}")
            if kind == "card":
                row = dict(fills=(int(word[4], 16), int(word[3])), needs=dict(move=word[5], work=word[6]))
            elif kind == "move":
                size = int(word[4])
                row = dict(reads=(int(word[2], 16), size), fills=(int(word[3], 16), -(-size // 16) * 16),
                           source="card", needs=dict(card=word[5], work=max(word[6], word[7], key=rank)))
            elif word[0] == "work":
                kernels = [part.rpartition(":")[0] for part in word[7].split(",")]
                row = dict(reads=(int(word[2], 16), int(word[3])), source="move", needs=dict(move=word[6]), kernels=kernels)
            else:
                row = dict(needs={})
            row["needs"] = {name: int(value) for name, value in row["needs"].items() if value.strip() != "-"}
            rows[kind].append(row)
    for kind in KINDS:
        for number, row in enumerate(rows[kind]):
            for name, value in row["needs"].items():
                if not 0 <= value < len(rows[name]):
                    wrong.append(f"{kind} {number}: waits for {name} {value}, which is not in the list")
    return rows, wrong


def rank(word):
    return -1 if word.strip() == "-" else int(word)


def finished(rows):
    """For each line, the last card read, move and work that have certainly finished when it starts; None for a ring."""
    before = {kind: [] for kind in KINDS}
    while any(len(before[kind]) < len(rows[kind]) for kind in KINDS):
        moved = False
        for kind in KINDS:
            while (at := len(before[kind])) < len(rows[kind]):
                sources = [(kind, at-1)] * bool(at) + list(rows[kind][at]["needs"].items())
                if any(number >= len(before[name]) for name, number in sources):
                    break
                known = dict.fromkeys(KINDS, -1)
                for name, number in sources:
                    for other, value in {**before[name][number], name: number}.items():
                        known[other] = max(known[other], value)
                before[kind].append(known)
                moved = True
        if not moved:
            return None, [f"{kind} {len(before[kind])}" for kind in KINDS if len(before[kind]) < len(rows[kind])]
    return before, []


def meet(one, two):
    return one[0] < two[0] + two[1] and two[0] < one[0] + one[1]


def check(text, kernels=None):
    """All problems of a list, as sentences. An empty answer: safe at any speed of card, bus and processors."""
    rows, wrong = read(text)
    if kernels is not None:
        for number, row in enumerate(rows["work"]):
            wrong += [f"work {number}: the guest has no kernel {name!r}" for name in row.get("kernels", ()) if name not in kernels]
    if any("not in the list" in line or "expected number" in line for line in wrong):
        return wrong
    for kind, key, place, (low, high) in (("card", "fills", "the cartridge", CARTRIDGE), ("move", "reads", "the cartridge", CARTRIDGE),
                                          ("move", "fills", "RDRAM", RDRAM), ("work", "reads", "RDRAM", RDRAM)):
        wrong += [f"{kind} {number}: {key} bytes outside {place}" for number, row in enumerate(rows[kind])
                  if key in row and not low <= row[key][0] <= sum(row[key]) <= high]
    before, ring = finished(rows)
    if ring:
        return wrong + [f"lines wait on each other: {', '.join(ring)} can never start"]
    for filler, reader in (("card", "move"), ("move", "work")):
        last, homes = {}, {}
        for number, row in enumerate(rows[reader]):
            if "reads" not in row:
                continue
            source = row["needs"].get(filler)
            if source is None:
                homes[row["reads"]] = number
                continue
            start, size = rows[filler][source]["fills"]
            if not start <= row["reads"][0] <= row["reads"][0] + row["reads"][1] <= start + size:
                wrong.append(f"{reader} {number}: reads bytes that {filler} {source} did not fill")
            last[source] = number
        # Readers run in order, so only the last one of each filling matters.
        held = [(space, number, "its home") for space, number in homes.items()]
        for number, row in enumerate(rows[filler]):
            keep = []
            for item in held:
                if not meet(item[0], row["fills"]):
                    keep.append(item)
                elif item[1] > before[filler][number][reader]:
                    wrong.append(f"{filler} {number}: fills space that {reader} {item[1]} may still read ({item[2]})")
            held = keep + [(row["fills"], last.get(number, -1), f"{filler} {number}")]
    return wrong


def names(path):
    text = path.read_text()
    return set(json.loads(text)) if text.lstrip().startswith("{") else set(text.split("\n")) - {""}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("list", type=Path)
    parser.add_argument("--kernels", type=Path)
    args = parser.parse_args()
    problems = check(args.list.read_text().splitlines(), names(args.kernels) if args.kernels else None)
    print("\n".join(problems) or "safe at any speed" + ("" if args.kernels else "; kernel names not checked"))
    raise SystemExit(bool(problems))
