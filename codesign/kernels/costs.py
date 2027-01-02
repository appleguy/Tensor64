"""What one launch of a kernel costs, and how we know. costs.json is written by record.py."""
from functools import lru_cache
import json
from pathlib import Path


@lru_cache(None)
def table():
    return json.loads(Path(__file__).with_name("costs.json").read_text())


def cost(name):
    """(us from start to halt, standing). The console's time wins over the event time. An unknown name stops."""
    if name not in table():
        raise KeyError(f"kernel library has no cost for {name!r}; add the program to codesign/kernels/record.py")
    row = table()[name]
    for standing in ("console", "event"):
        if standing in row:
            return row[standing]["us"], f"{standing}: {name}"
    raise KeyError(f"{name!r} has no measured or event cost")


def transfers(name):
    """Every RSP memory transfer of one launch: [start us, length us, load or store, bytes], from the event run."""
    if "transfers" not in table()[name]:
        raise KeyError(f"{name!r} has no list of transfers; a whole matrix is listed by 64-row block, see blocks()")
    return table()[name]["transfers"]


def blocks(name):
    """A whole-matrix launch by 64-row block: [start us, length us, bytes loaded, bytes stored]."""
    return table()[name]["blocks"]
