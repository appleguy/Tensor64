"""Bind the address domains of the Image C controller to the token solve."""
from dataclasses import asdict, replace
from pathlib import Path

from codesign.tick_e2e.cart_pending import score_pending, service_overlap
from codesign.tick_e2e.cart_candidates import PageShape, rank_layouts
from joint_ring_v8 import lower_pages, rolling_space
from joint_placement_v8 import load as placement


def bank(address):
    return (address >> 24) & 3


def bounds(spec):
    return {key:spec[key] for key in ("grants","reservations")}


def page_spans(plan, pages, domain=None):
    """Prove guard containment, static exclusions and controller compatibility."""
    controller = Path(__file__).resolve().parent.parent/"tinybrain"/"v8_image_c_roll.h"
    _, guarded, _ = lower_pages(controller.read_text(), plan, pages, **(domain or {}))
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


def candidates(plan, domain, groups, previous=None, *, control=False):
    """Use a previous layout as a hint only while its guards are still free."""
    shape = PageShape(**domain["shape"])
    stock = page_spans(plan,None)
    incumbent = tuple(a for a,b in stock) if previous is None else tuple(previous)
    if (domain["bank_bytes"] != 1 << 24 or shape.guard_before != 4 or shape.guard_after != 4
            or shape.alignment != 2048 or any(hi-lo != shape.payload_bytes for lo,hi in stock)):
        raise ValueError("image and planner disagree on rolling geometry")
    free,excluded = rolling_space(plan,**bounds(domain))
    if not control:
        for address in incumbent:
            lo,hi = shape.guarded(address)
            if (not any(a <= lo and hi <= b for a,b in free) or
                    any(lo < b and a < hi for a,b in excluded)):
                incumbent = None
                break
    ranked = rank_layouts(groups, free=free,
                          excluded=excluded, shapes=(shape,)*len(stock), bank_for=bank,
                          original=incumbent, bank_bytes=domain["bank_bytes"])
    if not ranked.layouts:
        raise ValueError("no guarded layout fits" if ranked.complete else "page search budget exhausted")
    return ranked,incumbent or ranked.layouts[0].pages


def domains(policy, spec, schedule, token, waves, choices, initial, path, description):
    """Cross feasible RAM layouts with eligible controller mappings."""
    if policy not in ("control","solve"):
        raise ValueError("unknown cart selection")
    order = [f"experts.{p.transfers[0].band.layer}.bypass"
             for name,p,_ in token.streams if waves[name].ring]
    groups = {g["id"]:g for g in schedule["groups"]}
    plan = placement(path,description=description)
    domain = spec["rolling_domain"]
    ranked,incumbent = candidates(plan,domain,(groups[name] for name in order),
                                  schedule.get("rolling_pages"),control=policy=="control")
    scores = {r.pages:r.score for r in ranked.layouts if policy == "solve" or r.pages == incumbent}
    windows = {pages:page_spans(plan,pages,bounds(domain)) for pages in scores}
    # A bank match is exposure, not a measured delay. Rank it only after
    # modeled time and the previously calibrated RAM placement preference.
    costs = sorted({(l.penalty,s.tie_break) for l in choices for s in scores.values()})

    def option(layout,pages):
        rank = costs.index((layout.penalty,scores[pages].tie_break))
        return replace(layout,penalty=rank,rolling=pages)

    combined = tuple(option(l,p) for l in choices for p in scores)
    return combined,option(initial,incumbent),windows,scores,order,ranked.complete


def select_service_pages(emitted, waves, scores, *, incumbent=None):
    """Rank legal cart layouts on a frozen, verified controller witness."""
    if not scores or (incumbent is not None and incumbent not in scores):
        raise ValueError("expected legal rolling layouts and incumbent")
    sd, pi = [], []
    for i, (name, plan, _) in enumerate(emitted.streams):
        wave = waves[name]
        placements = {r.id: r.address for r in plan.reservations if r.space == "cart"}
        for ordinal, transfer in enumerate(plan.transfers):
            if transfer.cart is None:
                continue
            address = placements[transfer.cart]
            page = None
            if wave.ring:
                first = 0 if wave.ring.managed else wave.ring.first
                page = (first + ordinal) % len(wave.grants["cart"].windows)
            for rail, kind, offset, size in (
                (sd, "sd_issue", 0, transfer.band.sd_bytes),
                (pi, "pi_issue", transfer.band.pi_offset, transfer.band.pi_bytes),
            ):
                if kind not in transfer.events:
                    continue
                stamp = emitted.witness[f"{i}/{transfer.events[kind]}"]
                lo, hi = address + offset, address + offset + size - 1
                # A fixed transfer crossing banks has no per-bank service clock.
                endpoint = None
                if page is not None:
                    endpoint = "page", page
                elif lo >> 24 == hi >> 24:
                    endpoint = "bank", bank(lo)
                rail.append((stamp, endpoint))
    overlaps = service_overlap(sorted(sd, key=lambda row: row[0].start),
                               sorted(pi, key=lambda row: row[0].start))
    known = [(s, p, ticks) for (s, p), ticks in overlaps.items()
             if s is not None and p is not None]

    def same_bank(pages):
        banks = tuple(map(bank, pages))

        def resolve(endpoint):
            kind, value = endpoint
            return banks[value] if kind == "page" else value

        return sum(ticks for s, p, ticks in known if resolve(s) == resolve(p))

    exposure = {pages: same_bank(pages) for pages in scores}
    selected = min(scores, key=lambda pages: (exposure[pages], pages != incumbent,
                                              scores[pages].tie_break, pages))
    total = sum(overlaps.values())
    return selected, dict(candidates=len(scores), total_overlap_ticks=total,
                          same_bank_overlap_ticks=exposure[selected],
                          incumbent_same_bank_overlap_ticks=exposure.get(incumbent),
                          unknown_bank_overlap_ticks=total-sum(t for _, _, t in known))


def place_requests(groups, pages):
    """Update every template, including expert shapes absent from this route."""
    for name,group in groups.items():
        if name.endswith(".bypass"):
            for i,op,page,_ in group["actions"]:
                if op == "USE":
                    group["requests"][i]["cart"] = pages[page]


def bind_groups(groups, pages, order, expected):
    place_requests(groups, pages)
    actual = score_pending((groups[name] for name in order),pages,bank)
    if asdict(actual) != expected:
        raise ValueError("compiled issue order changed rolling exposure")


# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
