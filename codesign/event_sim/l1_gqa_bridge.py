"""CPU bridge and short-prefix service on the R1 decode graph, measured on GQAX.

For full-length comparisons use the repeated bridge sample. Explicit prefix
profiles use one panel group per length, including stress input every fourth
length. Scale writes retain the per-position average from uncached appends.
No profile accounts for RDRAM direction changes within the envelope.
"""
from functools import partial
import json
from pathlib import Path

from . import l1_gqa_group as M
from .calibrate_l1_gqa_bridge import DIGEST, LIVE, PATHS, ROM

CAL = json.loads(Path(__file__).with_name("l1_gqa_bridge_20261212.json").read_bytes())
if (CAL["digest"], CAL["phase"], CAL["rom"], CAL["hz"]) != (DIGEST, M.G.PHASE, ROM, M.T.COUNT_HZ):
    raise ValueError("bridge calibration identity")


class Bridge(M.Group):
    supports_prefix = True

    calibration = CAL

    def _price(self, path, burst):
        key = path + ("_burst" if burst else "")
        if path in LIVE:
            self.compact = path == "prefix_trim"
            return dict(launches=6, service=self.calibration["prefixes"][key][self.c.positions-1])
        if path in PATHS and self.c.positions == 128:
            return self.calibration["cases"][key]
        raise ValueError("choose a calibrated bridge path for this length")


def simulate(config=None, *, path="both", burst=False, order="under_up"):
    c = config or M.G.R.C.defaults()
    factory = partial(Bridge, split=True, arithmetic="exact", qkv="exact",
                      order=order, path=path, burst=burst)
    rep, sched, graph = M.run_group(c, factory, CAL, path, burst, order)
    rep["attention"].update(
        positions=c.positions, case_samples=2 if path in LIVE else 48,
        stress_fixture=path in LIVE and c.positions % 4 == 0,
        full_storage=True, envelope="CPU and RSP service excluding PI submit and final drain")
    return rep, sched, graph
