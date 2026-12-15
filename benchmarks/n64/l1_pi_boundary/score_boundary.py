"""Audit each first-read guest record against the bytes in a pinned synthetic ROM."""
from collections import Counter
from pathlib import Path
from statistics import median
import json
import re
import struct
import sys
import uuid
import zlib

from layout import BASE, OFFSET, STIMULUS, digest, need, validate

PROFILES = (0x010F0505, 0x000F0305, 0x000F0305, 0x010F0505)
MODES = ("control", "e3fix", "e3fix", "control")
STEPS = (0, 8, 24, 4096, 8184)
TRIALS = 16
GROUPS = 16
TOTAL = 376
LIMIT = 32


def parse_int(text, hexa=False):
    fmt = r"[0-9a-fA-F]{8}" if hexa else r"(?:0|[1-9][0-9]{0,9}|-1)"
    need(re.fullmatch(fmt, text), f"invalid number {text!r}")
    return int(text, 16 if hexa else 10)


def fields(row, kind, fmt):
    need(len(row) == 2 + len(fmt) and row[:2] == ["PIB", kind], f"expected {kind}")
    return tuple(parse_int(x, h == "h") for x, h in zip(row[2:], fmt))


def verify(text, rom):
    validate(rom)
    need(not any(l.startswith(("ERROR,", "T64BENCH,CRASH")) for l in text), "guest fault")
    lines = [x.split(",") for x in text if x.startswith("PIB")]
    need(lines and lines[0] == ["PIB", "START", "1", "E3fix-ceea59df", STIMULUS,
                               f"{BASE:08x}", str(GROUPS), str(TRIALS), str(LIMIT)], "layout")
    it = iter(lines[1:])

    def take(kind, fmt):
        return fields(next(it, []), kind, fmt)

    def fetch(index, prior, start, length, head):
        tag, side, base, size, actual_head, t, crc, hi, lo, inside, n = take("D", "ddhdddhdddd")
        need((tag, side, base, size, actual_head) == (index, prior, start, length, head),
             f"address or order at {index}/{prior}")
        need(0 < t < 93750000 and 0 <= n <= LIMIT and base % 8 == 0, "timeout, alignment or overflow")
        pos = OFFSET + (base - BASE)
        raw = bytearray(rom[pos:pos + size])
        need(len(raw) == size, "extent")
        expected = [0, 0, 0]
        changes = []
        prev = -1
        for _ in range(n):
            a, b, word, got, check = take("X", "dddhh")
            need((a, b) == (index, prior) and prev < word < length // 4, "witness sequence")
            prev = word
            want = struct.unpack_from(">I", raw, word * 4)[0]
            need(want == check and got != want, "witness value")
            struct.pack_into(">I", raw, word * 4, got)
            if word == head:
                expected[0] += int((want >> 16) != (got >> 16))
                expected[1] += int((want & 65535) != (got & 65535))
            else:
                expected[2] += 1
            changes.append([word, got, want])
        need([hi, lo, inside] == expected and zlib.crc32(raw) == crc, "raw data or mismatch classes")
        return dict(ordinal=index, far=prior, addr=start, bytes=size, head=head, ticks=t, crc=crc,
                    r1=hi, b1=lo, other=inside, bad_words=n, changes=changes)

    events = []
    incoming = set()
    for index in range(TRIALS * GROUPS):
        group, slot = divmod(index, TRIALS)
        n, g, j, before, active, end, restored, state = take("G", "dddhhhhh")
        need((n, g, j) == (index, group, slot), "group order")
        need(active == end == PROFILES[group % 4], "wrong window")
        need(before == restored and not (before & ~0x030FFFFF) and not (state & ~8), "restoration or PI")
        incoming.add(before)
        edge, d = divmod(slot - 1, len(STEPS))
        has_far = bool((group // 4) % 2 and slot)
        if has_far:
            events.append(fetch(index, 1, BASE + 0x100000, 65536, -1))
        addr = BASE + (edge + 1) * 131072 - STEPS[d] if slot else BASE + 0x3000
        at = STEPS[d] // 4 if slot else -1
        events.append(fetch(index, 0, addr, 8192, at))

    bad = sum(r["bad_words"] for r in events)
    terminal = take("DONE", "dddddddd")
    need(terminal == (1, 1, int(not bad), TRIALS * GROUPS, TOTAL, bad, bad, 0), "terminal record")
    need(len(events) == TOTAL and next(it, None) is None, "transfer count or trailing records")
    need(len(incoming) == 1, "entry profile changed")
    group_summary = {}
    for r in events:
        group, slot = divmod(r["ordinal"], TRIALS)
        kind = "far" if r["far"] else "within" if not slot else "start" if r["head"] == 0 else "cross"
        r.update(group=group, slot=slot, mode=MODES[group % 4], kind=kind,
                 conditioned=bool(group & 4) and not r["far"] and bool(slot))
    for k in sorted({r["mode"] + "_" + r["kind"] for r in events}):
        rows = [r for r in events if r["mode"] + "_" + r["kind"] == k]
        group_summary[k] = dict(count=len(rows), dirty=sum(bool(r["bad_words"]) for r in rows),
                                median_ticks=median(r["ticks"] for r in rows),
                                **{j:sum(r[j] for r in rows) for j in ["bad_words", "r1", "b1", "other"]})
    return dict(complete=True, raw_clean=not bad, bad_words=bad, transfers=len(events),
                bytes=sum(r["bytes"] for r in events), pre=next(iter(incoming)), summary=group_summary,
                rows=events)


def check(log, rom, console_session=None):
    raw = Path(log).read_bytes()
    media = Path(rom).read_bytes()
    lines = raw.decode("utf-8", "replace").splitlines()
    pins = [v for v in lines if v.startswith("ROM_SHA256=")]
    identities = [v for v in lines if v.startswith("T64RUNNER,SESSION,")]
    need(pins == ["ROM_SHA256=" + digest(media)], "ROM binding")
    if console_session is None:
        need(lines[0] == "EMU Ares, Vulkan ICDs disabled" and not identities, "emulator identity")
    else:
        need(str(uuid.UUID(console_session)) == console_session, "session id")
        need(identities == ["T64RUNNER,SESSION,id=" + console_session] and not any(
            x.startswith("EMU ") for x in lines), "console identity")
    result = verify(lines, media)
    result.update(evidence="PHYS" if console_session else "EMU", session=console_session,
                  rom=digest(media), log=digest(raw))
    return result


if __name__ == "__main__":
    print(json.dumps(check(*sys.argv[1:]), indent=2))
