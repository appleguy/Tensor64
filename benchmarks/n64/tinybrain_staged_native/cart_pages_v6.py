"""Bind the address domains of the Image C controller to the token solve."""
from dataclasses import asdict, replace
from pathlib import Path

from codesign.tick_e2e.cart_pending import score_pending
from joint_ring_v8 import lower_pages
from joint_placement_v8 import load as placement


def bank(address):
    return (address >> 24) & 3


def page_spans(plan, pages):
    """Prove guard containment, static exclusions and controller compatibility."""
    controller = Path(__file__).resolve().parent.parent/"tinybrain"/"v8_image_c_roll.h"
    _, guarded, _ = lower_pages(controller.read_text(), plan, pages)
    windows = tuple((lo+4, hi-4) for lo,hi in guarded)
    if any(bank(lo) != bank(hi-1) for lo,hi in windows):
        raise ValueError("rolling page crosses a bank")
    return windows


def bind_wave(w, windows):
    if not w.ring.managed or not w.ring.split_pi:
        raise ValueError("page placement requires managed split PI")
    grant = w.grants["cart"]
    if tuple(b-a for a,b in grant.windows) != tuple(b-a for a,b in windows):
        raise ValueError("rolling page geometry changed")
    # Only these disjoint windows are granted. The aperture is an outer
    # address bound, not a grant of the gap between the two banks.
    aperture = min(a for a,b in windows)-w.ring.guard, max(b for a,b in windows)+w.ring.guard
    return replace(w, grants={**w.grants,"cart":replace(grant,windows=windows)},
                   ring=replace(w.ring,aperture=aperture))


def domains(policy, spec, schedule, token, waves, choices, initial, path, description):
    """Cross feasible RAM layouts with eligible controller mappings."""
    if policy not in ("control","solve"):
        raise ValueError("unknown cart selection")
    candidates = tuple(tuple(row) for row in spec["rolling_page_layouts"])
    incumbent = tuple(schedule.get("rolling_pages",candidates[0]))
    if incumbent not in candidates:
        raise ValueError("unrecognized rolling incumbent")
    if policy == "control":
        candidates = (incumbent,)
    order = [f"experts.{p.transfers[0].band.layer}.bypass"
             for name,p,_ in token.streams if waves[name].ring]
    groups = {g["id"]:g for g in schedule["groups"]}
    plan = placement(path,description=description)
    windows, scores = {}, {}
    for pages in candidates:
        windows[pages] = page_spans(plan,pages)
        scores[pages] = score_pending((groups[name] for name in order),pages,bank)
    # A bank match is exposure, not a measured delay. Rank it only after
    # modeled time and the previously calibrated RAM placement preference.
    costs = sorted({(l.penalty,s.tie_break) for l in choices for s in scores.values()})

    def option(layout,pages):
        rank = costs.index((layout.penalty,scores[pages].tie_break))
        return replace(layout,penalty=rank,rolling=pages)

    domain = tuple(option(l,p) for l in choices for p in candidates)
    return domain,option(initial,incumbent),windows,scores,order


def bind_groups(groups, pages, order, expected):
    """Update every template, including expert shapes absent from this route."""
    for name,group in groups.items():
        if name.endswith(".bypass"):
            for i,op,page,_ in group["actions"]:
                if op == "USE":
                    group["requests"][i]["cart"] = pages[page]
    actual = score_pending((groups[name] for name in order),pages,bank)
    if asdict(actual) != expected:
        raise ValueError("compiled issue order changed rolling exposure")


# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
