"""Reconstruct the entire ordered first-read trace from the captured deltas."""

import json
import re
import struct
import sys
import uuid
import zlib
from pathlib import Path

from layout import BASE, SERIES, STIMULUS, digest, modes, need, validate

# Four fixed Williams permutations. LAT and PGS stay fixed.
ORDER = (0, 1, 3, 2, 1, 2, 0, 3, 2, 3, 1, 0, 3, 0, 2, 1)
N = 416
TOTAL = N * 2 * 256


def parse_int(text, hexa=False):
    fmt = r"[0-9a-fA-F]{8}" if hexa else r"(?:0|[1-9][0-9]{0,9}|-1)"
    need(re.fullmatch(fmt, text), f"invalid number {text!r}")
    return int(text, 16 if hexa else 10)


def fields(row, kind, fmt):
    need(len(row) == 2 + len(fmt) and row[:2] == ["PIT", kind], f"expected {kind}")
    return tuple(parse_int(x, h == "h") for x, h in zip(row[2:], fmt))


def verify(text, rom, series):
    expected = modes(series)
    validate(rom)
    need(
        not any(l.startswith(("ERROR,", "T64BENCH,CRASH")) for l in text), "guest fault"
    )
    lines = [x.split(",") for x in text if x.startswith("PIT")]
    need(
        lines
        and lines[0]
        == [
            "PIT",
            "START",
            "1",
            "E3fix-ceea59df",
            STIMULUS,
            "17",
            "416",
            "256",
            "2048",
            "8192",
        ],
        "start",
    )
    it = iter(lines[1:])
    total_bad = total_dirty = total_bytes = 0
    incoming = set()
    blocks = []
    seen = set()
    for k in range(256):
        b, m, intra, lead, length, old, p, q, restore, state, t, lo, hi, d, n, crc = (
            fields(next(it, []), "B", "dddddhhhhhdddddh")
        )
        turn, sub = divmod(k, 16)
        r = turn // 4
        # The program walks different permutations in the four positions.
        idx = (sub * 5 + 3 * r + 4 * (turn % 4)) % 16
        need(
            (b, m, intra, lead) == (k, ORDER[turn], int(idx % 8 >= 4), 8 * (idx % 4)),
            "design",
        )
        need(length == (40 if idx >= 8 else lead + 16) and length % 8 == 0, "length")
        need((r, m, idx) not in seen, "duplication")
        seen.add((r, m, idx))
        need(
            old == restore
            and p == q == expected[m]
            and state & 7 == 0
            and not old & 0xFCF00000,
            "profile",
        )
        incoming.add(old)
        need(
            len(incoming) == 1
            and 0 < lo <= hi <= 1000000
            and lo * (2 * N - 1) + hi <= t <= hi * (2 * N - 1) + lo,
            "timers",
        )
        need(
            0 <= d <= min(n, 2 * N) and 0 <= n <= min(2048, 8192 - total_bad),
            "overflow",
        )
        changes = []
        by_request = {}
        prev = (-1, -1)
        for _ in range(n):
            key, i, j, x = fields(next(it, []), "X", "dddh")
            need(
                key == k and prev < (i, j) and 0 <= i < 2 * N and 0 <= j < length // 4,
                "edit order",
            )
            by_request.setdefault(i, []).append((j, x))
            prev = (i, j)
        need(len(by_request) == d, "dirty count")
        raw = bytearray()
        for i in range(2 * N):
            index = i % N
            rev = bool(r % 2) if i < N else not bool(r % 2)
            page = 432 - index if rev else 17 + index
            pos = (page << 17) + 4096 * intra - lead
            raw.extend(struct.pack(">III", k * 832 + i, BASE + pos, length))
            start = len(raw)
            raw.extend(rom[pos : pos + length])
            for j, x in by_request.get(i, ()):
                want = struct.unpack_from(">I", rom, pos + 4 * j)[0]
                need(x != want, "redundant edit")
                struct.pack_into(">I", raw, start + 4 * j, x)
                changes.append([i, page, 4 * j - lead, want, x])
        need(zlib.crc32(raw) == crc, "trace CRC")
        blocks.append(
            {
                "block": k,
                "round": r,
                "profile": m,
                "intra": intra,
                "lead": lead,
                "length": length,
                "family": "fixed40" if idx >= 8 else "tail16",
                "ticks": t,
                "minimum": lo,
                "maximum": hi,
                "dirty": d,
                "wrong": n,
                "crc": crc,
                "changes": changes,
            }
        )
        total_bad += n
        total_dirty += d
        total_bytes += length * 2 * N
    end = fields(next(it, []), "DONE", "dddddddd")
    need(
        end
        == (1, 1, int(total_bad == 0), 256, TOTAL, total_bytes, total_dirty, total_bad)
        and next(it, None) is None,
        "terminal",
    )
    return {
        "complete": True,
        "raw_clean": not total_bad,
        "bad_words": total_bad,
        "dirty": total_dirty,
        "transfers": TOTAL,
        "bytes": total_bytes,
        "pre": next(iter(incoming)),
        "rows": blocks,
    }


def check(log, rom, series, console_session=None):
    raw = Path(log).read_bytes()
    media = Path(rom).read_bytes()
    lines = raw.decode("utf-8", "replace").splitlines()
    need(lines, "empty capture")
    pins = [v for v in lines if v.startswith("ROM_SHA256=")]
    identities = [v for v in lines if v.startswith("T64RUNNER,SESSION,")]
    need(pins == ["ROM_SHA256=" + digest(media)], "ROM binding")
    if console_session is None:
        need(
            lines[0] == "EMU Ares, Vulkan ICDs disabled" and not identities,
            "emulator identity",
        )
    else:
        need(str(uuid.UUID(console_session)) == console_session, "session id")
        need(
            identities == ["T64RUNNER,SESSION,id=" + console_session]
            and not any(x.startswith("EMU ") for x in lines),
            "console identity",
        )
    result = verify(lines, media, series)
    result.update(
        series=series,
        evidence="PHYS" if console_session else "EMU",
        session=console_session,
        rom=digest(media),
        log=digest(raw),
    )
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series", choices=SERIES)
    parser.add_argument("log")
    parser.add_argument("rom")
    parser.add_argument("--session", help="Physical session UUID from the runner")
    parser.add_argument(
        "--full", action="store_true", help="Include block-level changes"
    )
    args = parser.parse_args()
    result = check(args.log, args.rom, args.series, args.session)
    if not args.full:
        result.pop("rows")
    print(json.dumps(result, sort_keys=True))
    # A valid capture can contain incorrect reads. Distinguish this from clean data.
    sys.exit(0 if result["raw_clean"] else 2)
