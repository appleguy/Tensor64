"""The one cartridge bus price. Every tool takes its default from here, and the default is PWD0.

A slower rate belongs to an old recorded build. A tool gives the name of its old rate, and the old rate is used only
when the run asks for it: T64_BUS_REPLAY=<name>, or T64_BUS_REPLAY=recorded for each tool's own recording."""
import json
import os
from fractions import Fraction
from pathlib import Path

PRICE = json.loads((Path(__file__).with_name("pwd0.json")).read_text())
REPLAY = PRICE["replay"]
COUNT_HZ = 46_875_000


def replaying(old):
    """True when this run names the old rate."""
    if old not in REPLAY:
        raise ValueError(f"no recorded bus rate called {old!r}")
    asked = os.environ.get("T64_BUS_REPLAY")
    if asked and asked != "recorded" and asked not in REPLAY:
        raise ValueError(f"T64_BUS_REPLAY={asked!r} is not a recorded bus rate; use one of {sorted(REPLAY)}")
    return asked in ("recorded", old)


def price(old=None):
    return REPLAY[old] if old is not None and replaying(old) else PRICE


def rate(old=None):
    """Bytes a second."""
    return price(old)["rate_MBps"] * 1e6


def ticks_per_byte(old=None):
    return COUNT_HZ / rate(old)


def count_law(old, setup, slope):
    """(ticks a start, ticks a byte) as exact fractions: PWD0, or the recorded law given by the caller."""
    if replaying(old):
        return Fraction(setup), Fraction(slope)
    return (Fraction(str(PRICE["fixed_us"])) * COUNT_HZ / 1_000_000,
            Fraction(COUNT_HZ) / (Fraction(str(PRICE["rate_MBps"])) * 1_000_000))


def source(old=None):
    return price(old)["source"]


def require(mbps, where):
    if mbps < PRICE["floor_MBps"]:
        raise ValueError(f"{where}: {mbps:g} MB/s is slower than PWD0; name the old build with replay_bus to replay it")
