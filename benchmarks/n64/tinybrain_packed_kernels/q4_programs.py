"""TB4C/TB4S cold-load sensitivity for a single b18 Q4 reader safe point.

Keep joint_strip_v8.linked_programs for the inclusive hardware comparison.
Here a safe point is one whole matrix or one gate/up batch, bracketed by
drains. Do not carry page state across calls or change arm within a link.
Run from the repo as python -m benchmarks.n64.tinybrain_packed_kernels.q4_programs SCORE
using the Tick environment.
"""
from dataclasses import asdict
from functools import lru_cache
import json
import math
from pathlib import Path
import sys

from benchmarks.n64.tinybrain_staged_native import joint_strip_v8 as measured
from codesign.tick_e2e.imem_paging import Window, ImemPageModel
from codesign.tick_e2e.joint_homes import Page, Program, page_actions
from codesign.tick_e2e.joint_programs import choose_program
from codesign.tick_e2e.sp_dma_count_spin import PARAMETERS, estimate_count


PHASES = {"prefill": (1,), "d1": (2,), "d2": (3,), "d3": (4,), "decode": (2, 3, 4)}
PAGES = {"stock": Page("q4", "tb_pk_q4_start", 512, "low", 0),
         "strip": Page("q4s", "tb_pk_q4s_start", 832, "low", 0)}
WINDOWS = (Window("low", 0, 2048),)
ROMS = {
    "stock": "ba5ac531d1bb9bed3c2b440c0c8df144b06f08e2e5a033be8f883e8f908dac0b",
    "strip": "e9455c51114db6799c1a384e93e70c67c2ea47dd06900e0288a87de3b9f5a1d5",
}
CONST = next(row for row in PARAMETERS["directions"]["to_dmem"]["rows"] if row["size"] == 16)
CONST_TICKS = math.ceil(estimate_count("to_dmem", 16))
# Modeled extra CPU-visible service for the constants command, never an
# observed price in this link. Zero leaves it in the per-call residual.
SCENARIOS = (0, CONST["median_lower_count"], CONST_TICKS, CONST["median_upper_count"])


@lru_cache(None)
def image_ticks(arm):
    page = PAGES[arm]
    return page_actions(Program(arm, WINDOWS, (page,), ((page.name,),)))[0]["ticks"]


def _captures(score):
    if not score["matched"] or score["run_mismatches"]:
        raise ValueError("unmatched strip comparison")
    captures = {}
    for arm, key in (("stock", "baseline"), ("strip", "strip")):
        cap = score[key]["captures"]["strip-" + arm]
        qc = cap["result"]["qcheck"]
        if (cap["rom"] != ROMS[arm] or qc["strip"] != int(arm == "strip")
                or qc["diff"] or qc["mask"] != 63 or qc["words"] != 384):
            raise ValueError("unexpected ROM or opposite-kernel check")
        captures[arm] = cap
    left, right = (captures[a]["result"] for a in PAGES)
    if left["placement"] != right["placement"] or left["packed"] != right["packed"]:
        raise ValueError("unmatched packed layout")
    return captures


def _loads(phase):
    # project_matrix drains after each matrix, v8x_execute after each
    # complete batch. This link starts gate first, then up on the same page.
    # 384 attention packets = 12*(12 Q + 4 K + 4 V + 12 O).
    proj, mix = phase["projection"], phase["mix"]
    d4, d6 = proj["d4"], proj["d6"]
    if (proj["attn"] != 384 or d4 % 12 or d6 % 12 or
            proj["drains"] != 48 + (d4+d6)//12 or mix["drains"] != mix["batches"]
            or mix["packets"] != 16*mix["batches"]):
        raise ValueError("unrecognized b18 drain schedule")
    return dict(q=12, k=12, o=12, gate=mix["batches"], up=0, down_q4=d4//12)


def _prices(score, phase):
    caps = _captures(score)
    stock, strip = (caps[a]["result"] for a in PAGES)
    profiles = measured.profiles(stock, strip)
    indices = PHASES[phase]
    loads = [_loads(stock["phases"][i]) for i in indices]
    if loads != [_loads(strip["phases"][i]) for i in indices]:
        raise ValueError("different cold boundaries")
    rates = {}
    for role, (width, _) in measured.ROLES.items():
        row = {"width": width, "valid_bytes": measured.VALID_BYTES[width],
               "loads_inferred": sum(x[role] for x in loads)}
        for arm in PAGES:
            cells = [profiles[arm][i, role, width] for i in indices]
            calls = sum(x.calls for x in cells)
            ticks = sum(x.ticks for x in cells)
            if calls < max(row["loads_inferred"], 1):
                raise ValueError("bad projection count")
            row["calls"] = calls
            row[arm] = {"ticks": ticks, "mean": ticks/calls}
        rates[role] = row
    return rates


def _check_batch(requests):
    # A packet may serve several positions before release. The reader's
    # fanout is constant within one matrix or one expert batch.
    if not requests or any(type(n) is not int or not 1 <= n <= 32 for _,n in requests):
        raise ValueError("bad fanout")
    role, n = requests[0]
    if any(k != n for _,k in requests):
        raise ValueError("fanout varies within one reader batch")
    if role == "gate" and len(requests) == 16:
        seen = dict(gate=0, up=0)
        for r, _ in requests:
            if r not in seen:
                raise ValueError("crossed gate/up drain")
            seen[r] += 1
            if seen["up"] > seen["gate"] or seen["gate"] > 8:
                raise ValueError("gate must precede corresponding up")
    elif ({"q": 12, "k": 4, "o": 12, "down_q4": 12}.get(role) != len(requests)
          or any(r != role for r, _ in requests)):
        raise ValueError("expected a complete Q4 matrix or gate/up batch")


def _residual(price, arm, constant):
    return price[arm]["ticks"] - price["loads_inferred"]*(image_ticks(arm)+constant)


def programs(score, phase, requests, *, constant=CONST_TICKS):
    """Return fixed stock and strip Programs for one cold-through-drain wave.

    Pass (role, positive fanout) per ordered packet. The documented names
    are q, k, o, gate, up, down_q4. All packets have 64 output rows.
    Each request has one whole consumer. Charge the caller's outer drain
    separately. No prepaid flag or incoming resident_pages for these Programs.
    """
    if type(constant) is not int or constant < 0:
        raise ValueError("bad constants service")
    requests = tuple(requests)
    _check_batch(requests)
    prices = _prices(score, phase)
    result = []
    for arm, page in PAGES.items():
        choices = []
        paid = dict.fromkeys(prices, 0)
        for i, (role, fanout) in enumerate(requests):
            rate = prices[role]
            # Round only at the cumulative boundary, even for interleaved roles.
            num = _residual(rate, arm, constant)
            den = rate["calls"]
            previous = paid[role]
            paid[role] += fanout
            ticks = ((num*paid[role] + den//2)//den - (num*previous + den//2)//den)
            # choose_program prices the halted IMEM DMA itself. Only the
            # first use also posts the serialized DMEM constant transfer.
            choices.append([((page.name,), ticks + (constant if i == 0 else 0))])
        result.append(choose_program(arm, WINDOWS, (page,), choices))
    return tuple(result)


def export(score):
    caps = _captures(score)
    prices = {phase: _prices(score, phase) for phase in PHASES}
    result = dict(hz=46875000, measured="TB4C/TB4S inclusive QSTRIP ticks and calls",
                  inferred="loads_inferred from reader drains, not a measured load counter",
                  model="IMEM and constant service redistributed, one cold start per batch",
                  constant_to_dmem_count=estimate_count("to_dmem", 16),
                  constant_ticks=CONST_TICKS,
                  placement_pin=caps["stock"]["result"]["placement"]["pin"],
                  matched_reader="8256378cb48cde0615a867d704f55a1c57848eba",
                  kernel="280f943a8c48273b991f6ff358e4d68ca357095f",
                  arms={}, phases=prices, cold_sensitivity={})
    for arm, page in PAGES.items():
        cap = caps[arm]
        result["arms"][arm] = dict(
            **{k: cap[k] for k in ("rom", "runner", "usb")},
            page=asdict(page), image_count=image_ticks(arm),
            image_fit_interval=ImemPageModel().halted.interval_ticks(page.size),
            footprint={n: measured.footprint(arm, n) for n in measured.VALID_BYTES},
            packet={n: dict(valid_bytes=size, pi_bytes=(size+511)//512*512,
                            launches=n//32 if arm=="stock" else 1,
                            dma_count=n//256+n//32+(n//32 if arm=="stock" else 9),
                            raw_live=64 if arm=="stock" else 64*(n//32))
                    for n,size in measured.VALID_BYTES.items()})
    for phase, group in prices.items():
        for price in group.values():
            for arm in PAGES:
                price[arm]["residual_mean"] = _residual(price, arm, CONST_TICKS)/price["calls"]
        # Sensitivity to one fanout-1 matrix/batch, including the image
        # switch but not the caller drain. Prefill is intentionally a
        # counterfactual here; it generally serves many positions per packet.
        runs = result["cold_sensitivity"][phase] = {}
        for key, sequence in dict(q=["q"]*12, k=["k"]*4, o=["o"]*12,
                                  gate_up=["gate","up"]*8, down_q4=["down_q4"]*12).items():
            totals = runs[key] = {}
            for constant in SCENARIOS:
                opts = programs(score, phase, [(r,1) for r in sequence], constant=constant)
                totals[constant] = {p.name: sum(p.compute)+sum(x["ticks"] for x in page_actions(p))
                                    for p in opts}
    return result


if __name__ == "__main__":
    print(json.dumps(export(json.loads(Path(sys.argv[1]).read_text())), indent=2))

# Codex GPT-6 · codex-01a2b940-8c88-7dd0-9cb7-57f139d15df0 · trial-r79.1
