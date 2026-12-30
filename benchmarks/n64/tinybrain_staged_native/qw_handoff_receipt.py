"""Validate and score the warm L0 V0/V1 bound-four QW handoff."""
from argparse import ArgumentParser
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re


HZ = 46_875_000
SCOPE = re.compile(r"TBDS,QWMETA,i=2,hz=46875000,end=(\d+),base=(\d+),"
                   r"rows=(\d+),drop=(\d+),o=(\d+)")
ROW = re.compile(r"TBDS,QWSPAN,n=(\d+),k=(\d+),id=(\d+),t=(\d+),a=(\d+),v=(\d+)")
KINDS = {
    16: "RSP submit", 17: "SP DMA submit", 18: "SP DMA wait", 19: "SP idle wait",
    20: "SP halted wait", 21: "SP signal wait", 22: "CPU fold", 30: "K release",
    31: "SP DMA RDRAM address", 32: "PI issue", 33: "PI addresses",
    34: "PI idle observation", 35: "PI restore", 36: "action acknowledgment",
    37: "V preparation returned", 38: "V project",
}
PACKETS = ((16178912, 304547840), (16179014, 304600064))
TIMED = {18, 19, 20, 21, 22, 34, 38}
ACTIONS = {3: "PI issue", 4: "PI join/restore", 5: "USE", 6: "RELEASE"}


@dataclass(frozen=True)
class Event:
    n: int
    kind: int
    id: int
    tick: int
    arg: int
    value: int

    @property
    def stop(self):
        return self.tick + (self.value if self.kind in TIMED else 0)


def union(parts):
    joined = []
    for lo, hi in sorted(parts):
        if hi <= lo:
            continue
        if joined and lo <= joined[-1][1]:
            joined[-1] = (joined[-1][0], max(hi, joined[-1][1]))
        else:
            joined.append((lo, hi))
    return sum(hi-lo for lo, hi in joined)


def one(rows, kind):
    selected = [r for r in rows if r.kind == kind]
    if len(selected) != 1:
        raise ValueError(f"expected one {KINDS[kind]}")
    return selected[0]


def interval_overlap(lo, hi, start, stop):
    return max(0, min(hi, stop) - max(lo, start))


def packet_score(rows, id, landing):
    issue, addresses, idle, restore, project = (one(rows, kind) for kind in (32, 33, 34, 35, 38))
    if ((issue.value, addresses.value) != PACKETS[id-1]
            or (issue.arg & 5) != 1 or idle.arg & 4 or addresses.arg != landing
            or not (issue.tick == addresses.tick <= idle.tick <= idle.stop <= restore.tick <= project.tick)):
        raise ValueError("unexpected PI source, landing, status, or ordering")
    action = [r for r in rows if r.kind == 36]
    if ([(r.arg, r.value) for r in action] != [(op, id-1) for op in ACTIONS]
            or not (issue.tick <= action[0].tick <= idle.tick and
                    restore.tick <= action[1].tick <= project.tick <= project.stop <=
                    action[2].tick <= action[3].tick)):
        raise ValueError("unexpected QW action sequence")
    sp = [r for r in rows if r.kind in (18, 19, 20, 21)]
    fold = [r for r in rows if r.kind == 22]
    loads = [r for r in rows if r.kind == 17]
    sp_addr = [r for r in rows if r.kind == 31]
    if (not sp or not fold or not loads or not any(r.kind == 16 for r in rows)
            or [(r.tick, r.arg) for r in loads] != [(r.tick, r.arg) for r in sp_addr]
            or any(not project.tick <= r.tick <= r.stop <= project.stop for r in sp+fold+loads)):
        raise ValueError("missing project fold, submit, wait, or DMA address")
    if not any((landing & 0x1fffffff) <= r.value < (landing & 0x1fffffff) + 52224
               for r in sp_addr if not r.arg):
        raise ValueError("no recorded SP DMA fetch from the packet landing")
    covered = union((r.tick, r.stop) for r in sp+fold)
    return dict(id=id, lba=issue.value, pi_source=addresses.value, landing=landing,
                pi_issue=issue.tick, pi_first_idle=idle.stop, pi_restore=restore.tick,
                pi_initially_busy=bool(idle.arg & 3), pi_poll_start=idle.tick,
                pi_poll_ticks=idle.value, pi_idle_to_restore_ticks=restore.tick-idle.stop,
                project_start=project.tick, project_stop=project.stop,
                project_ticks=project.value, fold_ticks=union((r.tick, r.stop) for r in fold),
                sp_wait_ticks=union((r.tick, r.stop) for r in sp),
                sp_initially_busy_ticks=union((r.tick, r.stop) for r in sp if r.arg),
                project_other_ticks=project.value-covered, release=action[3].tick)


def decode(raw, *, expected_landings=None):
    """Return ordinary receipt lines and the bounded handoff scope."""
    lines = raw.splitlines() if isinstance(raw, str) else list(raw)
    prefix = ("TBDS,QWMETA,", "TBDS,QWSPAN,")
    rows = [i for i, line in enumerate(lines) if line.startswith(prefix)]
    ids = [i for i, line in enumerate(lines) if line.startswith("TBDS,IDS,")]
    if not rows or len(ids) != 1 or rows != list(range(rows[0], ids[0])):
        raise ValueError("handoff rows must immediately precede IDS")
    meta = SCOPE.fullmatch(lines[rows[0]])
    if not meta:
        raise ValueError("invalid handoff header")
    end, base, count, dropped, next_o = map(int, meta.groups())
    clean = lines[:rows[0]] + lines[ids[0]:]
    if dropped or count != len(rows)-1 or not 0 < count <= 1024 or not 0 < end < next_o < 2**32:
        raise ValueError("incomplete bounded K/V/O handoff")
    phase = [re.match(r"TBDS,PHASE,i=2,ticks=(\d+),", line) for line in clean
             if line.startswith("TBDS,PHASE,i=2,")]
    if len(phase) != 1 or not phase[0] or next_o > int(phase[0][1]) or base >= 2**32:
        raise ValueError("handoff outside first warm decision")
    events = []
    for i in rows[1:]:
        m = ROW.fullmatch(lines[i])
        if not m:
            raise ValueError("malformed handoff event")
        r = Event(*map(int, m.groups()))
        if r.n != len(events) or r.kind not in KINDS or r.id not in (0, 1, 2) or r.stop > end:
            raise ValueError("handoff event outside recorded scope")
        events.append(r)
    entry = one(events, 30)
    ready = one(events, 37)
    if entry is not events[0] or entry.tick or ready.arg or ready.value != 1:
        raise ValueError("expected K exit and one warm V row")
    landings = (entry.arg, entry.value)
    if (expected_landings is not None and expected_landings != landings) or landings[0] == landings[1]:
        raise ValueError("handoff landing differs from sealed arm")
    p, q = [packet_score([r for r in events if r.id == id], id, landings[id-1]) for id in (1, 2)]
    if not (ready.tick <= p["pi_issue"] <= q["pi_issue"] <= p["project_start"]
            <= p["release"] <= q["pi_poll_start"] <= q["project_start"] <= q["release"] == end):
        raise ValueError("expected B post before A USE and B join after A RELEASE")
    pre_idle = q["pi_poll_start"] if q["pi_initially_busy"] else q["pi_issue"]
    overlap = [interval_overlap(q["pi_issue"], t, p["project_start"], p["project_stop"])
               for t in (pre_idle, q["pi_first_idle"])]
    return clean, dict(phase=2, hz=HZ, base=base, wall_ticks=end, next_o_ticks=next_o,
                       pi1_overlap_v0_ticks=overlap, landings=landings, packets=[p, q],
                       events=[dict(asdict(r), name=KINDS[r.kind]) for r in events])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("usb_log", type=Path)
    parser.add_argument("--landings", nargs=2, type=lambda a: int(a, 0), metavar=("A", "B"))
    args = parser.parse_args()
    raw = re.sub(rb"(?<=\n)\x00+", b"", args.usb_log.read_bytes()).decode("ascii")
    _, result = decode(raw, expected_landings=tuple(args.landings) if args.landings else None)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

# Author · tensor64-profiler · Codex GPT-6 · 01a2c64b-e054-7cf0-b0d1-e5e052904cbd
