"""Plan page-contained native expert spans against the .359 resident manifest."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

from .v8_native_buffers import projection_runs
from .v8_native_combined import Transfer, price
from .v8_native_hybrid import expert_only, native_history
from .v8_native_overlap import ATTENTION, EXPERT, bands
from .v8_native_residency import PAGE, key, prompt_admissions, split_pi
from .v8_sd_answer import SECTOR, stages
from .v8_sd_profile import callbacks, guest_arm, observations

MODES = ("holes", "pages", "both")
QUOTAS = (1, 2, 3, 4, 12)
# Preserve virgin pages for the native long spans. Every native tail is <=25.
TAIL_LIMIT = 25


@dataclass(frozen=True, order=True)
class Extent:
    start: int
    end: int

    @property
    def size(self):
        return self.end - self.start


def cart_span(entry):
    return Extent(entry["offset"], entry["offset"] + SECTOR * entry["sectors"])


def validate_extents(grant, spans):
    last = grant.start
    for span in sorted(spans):
        if (span.start < last or span.end > grant.end or span.size <= 0
                or span.start % SECTOR or span.end % SECTOR):
            raise ValueError(f"invalid or conflicting cart extent {span}")
        last = span.end


def layout(manifest, scratch=None, holds=()):
    grant = Extent(*manifest["conditional_grant"])
    if manifest["page_B"] != PAGE or grant.start < 0 or grant.end > 0x03800000:
        raise ValueError("unsupported cartridge aperture")
    if grant.start >= grant.end or grant.start % PAGE or grant.end % PAGE:
        raise ValueError("grant must contain whole pages")
    for lo, hi, _ in manifest["reservations"]:
        if lo < grant.end and hi > grant.start:
            raise ValueError("grant overlaps an excluded region")
    scratch = manifest["scratch"] if scratch is None else scratch
    if len(scratch) != 2 or any(addr % PAGE for addr in scratch):
        raise ValueError("two aligned scratch pages required")
    scratch_pages = [Extent(addr, addr + PAGE) for addr in scratch]
    pins = [cart_span(entry) for entry in manifest["manifest"]]
    if any(len(split_pi(span.start, span.size)) != 1 for span in pins):
        raise ValueError("fixed pin crosses a PI page")
    reserved = sorted([*pins, *scratch_pages, *holds])
    validate_extents(grant, reserved)
    pin_pages = {span.start // PAGE * PAGE for span in pins}
    holes, pages, other = [], [], []
    for page in range(grant.start, grant.end, PAGE):
        end = page + PAGE
        touched = [span for span in reserved if span.start < end and span.end > page]
        if not touched:
            pages.append(Extent(page, end))
            continue
        gaps = holes if page in pin_pages else other
        cursor = page
        for span in touched:
            if cursor < span.start:
                gaps.append(Extent(cursor, span.start))
            cursor = min(end, span.end)
        if cursor < end:
            gaps.append(Extent(cursor, end))
    return grant, reserved, holes, pages, other


def take_best(gaps, size):
    fits = [gap for gap in gaps if gap.size >= size]
    if not fits:
        return None
    gap = min(fits, key=lambda g: (g.size, g.start))
    gaps.remove(gap)
    if gap.size > size:
        gaps.append(Extent(gap.start + size, gap.end))
    return gap.start


def validate_bindings(space, slots):
    grant, reserved, *_ = space
    spans = [cart_span(slot) for slot in slots]
    validate_extents(grant, [*reserved, *spans])
    if any(len(split_pi(span.start, span.size)) != 1 for span in spans):
        raise ValueError("expert slot crosses a PI seam")


def plan(rows, work, space, mode, quota):
    if mode not in MODES:
        raise ValueError(f"unknown pool {mode}")
    _, _, holes, unused_pages, _ = space
    holes = holes.copy() if mode != "pages" else []
    unused_pages = unused_pages.copy() if mode != "holes" else []
    pages_before = len(unused_pages)
    page_remainders = []
    selected = prompt_admissions(work, quota, 12)
    prompt = defaultdict(list)
    for row in rows:
        if row.phase == "prefill" and row.item in EXPERT and guest_arm(row) == "fast":
            band = work[row.file_call]
            tag = band.layer, band.expert
            if tag in selected:
                prompt[tag].append((row, band))
    bindings = {}
    entries = []
    for tag in sorted(selected):
        allocated = Counter()
        # Layer routing is available before its expert callbacks. No later
        # layer or decode observations participate in this allocation.
        for row, band in sorted(prompt[tag], key=lambda rb: (-rb[0].sectors, rb[0].index)):
            size = row.sectors * SECTOR
            if row.sectors <= TAIL_LIMIT:
                pool = "hole"
                addr = take_best(holes, size)
                if addr is None:
                    pool = "page"
                    addr = take_best(page_remainders, size)
            else:
                pool = "page"
                addr = None
                if unused_pages:
                    page = unused_pages.pop(0)
                    addr = page.start
                    if size < page.size:
                        page_remainders.append(Extent(addr + size, page.end))
            if addr is None:
                continue
            fingerprint = (*tag, row.item, band.number, *key(row))
            if fingerprint in bindings:
                raise ValueError("duplicate prompt owner")
            bindings[fingerprint] = dict(item=row.item, file_sector=row.file_sector,
                                         sectors=row.sectors, offset=addr, layer=tag[0],
                                         expert=tag[1], band=band.number, pool=pool,
                                         fill_callback=row.index, hit_callbacks=[])
            allocated.update(cached_spans=1, cached_B=size)
        eligible = prompt[tag]
        entries.append(dict(layer=tag[0], expert=tag[1], prompt_visits=eligible[0][1].jobs,
                            requested_spans=len(eligible),
                            requested_B=sum(r.sectors*SECTOR for r,_ in eligible),
                            cached_spans=allocated["cached_spans"], cached_B=allocated["cached_B"]))
    slots = sorted(bindings.values(), key=lambda x: (x["file_sector"], x["sectors"]))
    if len({(s["file_sector"], s["sectors"]) for s in slots}) != len(slots):
        raise ValueError("ambiguous exact file key")
    validate_bindings(space, slots)
    phases = defaultdict(Counter)
    transfers = {}
    published = set()
    for row in rows:
        if row.item not in EXPERT or guest_arm(row) != "fast":
            continue
        band = work[row.file_call]
        fingerprint = (band.layer, band.expert, row.item, band.number, *key(row))
        slot = bindings.get(fingerprint)
        if slot is None:
            continue
        hit = fingerprint in published
        if hit:
            slot["hit_callbacks"].append(row.index)
        else:
            if row.index != slot["fill_callback"] or row.phase != "prefill":
                raise ValueError("hit precedes the original cold read")
            published.add(fingerprint)
        transfers[row.index] = Transfer(hit, 0)
        phases[row.phase].update(fills=int(not hit), hits=int(hit),
                                 sd_saved_B=int(hit)*row.sectors*SECTOR, extra_pi_pieces=0)
    if len(published) != len(slots):
        raise ValueError("placement without a prompt fill")
    for slot in slots:
        slot["last_callback"] = max(slot["hit_callbacks"], default=slot["fill_callback"])
    placed = Counter(s["pool"] for s in slots)
    totals = {k: sum(p[k] for p in phases.values())
              for k in ("fills", "hits", "sd_saved_B", "extra_pi_pieces")}
    return dict(selected=entries, pools=dict(placed), whole_pages_used=pages_before-len(unused_pages),
                phases=dict(phases), total=totals, manifest=slots), transfers


def fixed_transfers(rows, manifest):
    by_key = {(s["item"], s["file_sector"], s["sectors"]) for s in manifest["manifest"]}
    if len(by_key) != len(manifest["manifest"]):
        raise ValueError("ambiguous fixed manifest")
    seen = set()
    fixed = {}
    for row in rows:
        if row.item not in ("head", *ATTENTION) or guest_arm(row) != "fast":
            continue
        fingerprint = row.item, *key(row)
        if fingerprint in by_key:
            fixed[row.index] = Transfer(fingerprint in seen, 0)
            seen.add(fingerprint)
    if seen != by_key:
        raise ValueError("unused fixed pin in b18")
    return fixed


def assess(manifest, hybrid, inputs, scratch=None, holds=()):
    space = layout(manifest, scratch, holds)
    tape, routes, scalar = (inputs[k] for k in ("tape", "routes", "scalar"))
    reqs = list(stages(tape, routes, "b18", inputs["census"]["vocabulary"]))
    rows = list(callbacks(reqs))
    work = bands(reqs, scalar)
    fixed = fixed_transfers(rows, manifest)
    parts, ctrl = projection_runs(inputs["census"], observations(inputs["physical"]), tape, routes, scalar)
    p18, pred18, hist18 = native_history(tape, routes, "b18")
    rebuilt, _ = expert_only(hist18)
    if [(r.phase, r.item, key(r)) for r in rows if r.item in EXPERT] != [
            (r.phase, r.item, key(r)) for r in rebuilt]:
        raise ValueError("expert-only replay differs from complete b18")
    p56, pred56, hist56 = native_history(tape, routes, "b56")
    rows56, work56 = expert_only(hist56)
    cases = {}
    for case, cr, cw, prompt, predictions, donor in (
            ("b18", rows, work, p18, pred18, hybrid["b18"]),
            ("b56", rows56, work56, p56, pred56, hybrid["longer"]["caps"])):
        out = {}
        widths = Counter(r.sectors for r in cr
                         if r.item in EXPERT and guest_arm(r) == "fast")
        if any(TAIL_LIMIT < n <= max((g.size//SECTOR for g in space[2]), default=0)
               for n in widths):
            raise ValueError("potentially hole-fit native width outside tail policy")
        for mode in MODES:
            out[mode] = {}
            for quota in QUOTAS:
                entry, extra = plan(cr, cw, space, mode, quota)
                if str(quota) in donor:
                    old = donor[str(quota)]
                    fields = ("layer", "expert", "prompt_visits")
                    if [[s[k] for k in fields] for s in entry["selected"]] != [
                            [s[k] for k in fields] for s in old["selected"]]:
                        raise ValueError("archived prompt selection changed")
                    entry["packed_donor"] = old["total"]
                if case == "b18":
                    timed = price(parts, ctrl, fixed | extra, {}, 0)
                    entry["chain_s"] = {p: x["exposed_s"] for p,x in timed.items()}
                out[mode][str(quota)] = entry
        cases[case] = dict(prompt=len(prompt), decisions=len(predictions), pools=out,
                           direct_expert_widths=dict(widths),
                           callback_domain="full" if case == "b18" else "expert-only")
    baseline = {p:x["exposed_s"] for p,x in price(parts, ctrl, fixed, {}, 0).items()}
    if any(abs(x-hybrid["b18"]["0"]["chain_25us"][p]) > 1e-10 for p,x in baseline.items()):
        raise ValueError("fixed-pin baseline changed")
    _, _, holes, pages, other = space
    return dict(evidence="SIM-UNVALIDATED", conditional_grant=manifest["conditional_grant"],
                scratch=manifest["scratch"] if scratch is None else scratch,
                holds=[[s.start, s.end] for s in holds],
                hole_histogram_sectors=dict(Counter(g.size//SECTOR for g in holes)),
                wholly_free_pages=[g.start for g in pages],
                reserved_partial_page_gaps=[[g.start, g.end] for g in other],
                fixed_baseline_b18_s=baseline, cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("map", "hybrid", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--scratch", nargs=2, type=lambda v: int(v, 0))
    parser.add_argument("--hold", action="append", default=[], metavar="START:END")
    args = parser.parse_args()
    manifest, hybrid = (json.loads(p.read_text()) for p in (args.map, args.hybrid))
    data = {}
    for name in ("census", "physical", "tape", "routes", "scalar"):
        raw = Path(hybrid["inputs"][name]).read_text()
        data[name] = raw if name in ("tape", "routes") else json.loads(raw)
    holds = [Extent(*[int(v, 0) for v in h.split(":")]) for h in args.hold]
    result = assess(manifest, hybrid, data, args.scratch, holds)
    result["inputs"] = dict(hybrid["inputs"], map=str(args.map), hybrid=str(args.hybrid))
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
