"""Bind the solver's fixed-extent ordinary b10 state bank."""

from dataclasses import dataclass
import re

TARGET = "tinybrain_joint_b10_moved"
STATE_IDS = {"jv", "jv_counts"}
DECLARATIONS = re.compile(
    r"(static struct \{\n    struct jg_cursor cursor;.*?\n\} jv;)"
    r"(\n)"
    r"(static struct jv_counts \{.*?\n\} jv_counts\[JP_PHASES\+1\];)",
    re.S,
)


@dataclass(frozen=True)
class Home:
    name: str
    address: int
    size: int
    existing: int


def load(doc):
    """Resolve the two orders admitted by the SDK's contiguous BSS allocation."""
    if "state" not in doc and "state_bank" not in doc:
        return ()
    if "state" not in doc or "state_bank" not in doc:
        raise ValueError("state home plan requires both state and state_bank")
    lo, end = doc["state_bank"]
    rows = doc["state"]
    if any(row.get("space")!="rdram" for row in rows):
        raise ValueError("state bank choices must be in RDRAM")
    entries = tuple(Home(row["id"], row["address"], row["size"], row["existing"])
                    for row in rows)
    if len(entries)!=2 or {home.name for home in entries}!=STATE_IDS:
        raise ValueError("state home plan must name jv and jv_counts once each")
    values = [lo, end]
    for home in entries:
        values.extend((home.address, home.size, home.existing))
    if any(type(value) is not int or value%8 for value in values):
        raise ValueError("state bank addresses and extents must be 8-byte aligned integers")
    if any(home.size<=0 for home in entries):
        raise ValueError("state homes require positive extents")
    for field in ("existing", "address"):
        first, second = sorted(entries, key=lambda home: getattr(home, field))
        if (getattr(first, field), getattr(first, field)+first.size,
                getattr(second, field)+second.size)!=(lo, getattr(second, field), end):
            raise ValueError("state homes must partition the same contiguous bank")
    if min(entries, key=lambda home: home.existing).name!="jv_counts":
        raise ValueError("state bank baseline does not match the b10 SDK declaration order")
    return tuple(sorted(entries, key=lambda home: home.address))


def moved(homes):
    return any(home.address!=home.existing for home in homes)


def apply(source, homes):
    if not moved(homes):
        return source
    # The pinned SDK emits these two native BSS objects in reverse declaration
    # order. Keep all intervening source and require exact post-link addresses.
    source, matches = DECLARATIONS.subn(r"\3\2\1", source)
    if matches!=1:
        raise ValueError("expected one native jv/jv_counts declaration pair")
    return (source.replace("TBJK,", "TBJM,").replace('"TBJK"', '"TBJM"')
            .replace('"tbjk29"', '"tbjm29"'))


def verify_link(nm, homes):
    actual = {}
    for line in nm.splitlines():
        fields = line.split()
        if len(fields)==4 and fields[-1] in STATE_IDS and fields[2] in {"b", "B"}:
            actual[fields[-1]] = (int(fields[0],16), int(fields[1],16))
    for home in homes:
        expected = (home.address, home.size)
        if actual.get(home.name)!=expected:
            raise ValueError(f"linked {home.name} is {actual.get(home.name)}, expected {expected}")


# Author · packed-lowering · Codex GPT-6 · session ID unavailable · trial-r79
