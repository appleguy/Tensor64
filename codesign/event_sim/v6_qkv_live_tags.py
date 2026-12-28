"""Conservative data-cache replay for the .251 resident L3 weight reader."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median

from . import v6_qkv_boundary as boundary
from . import v6_qkv_invalidate as inv

NAMES = (*inv.QK, "V0", "V1", "V2", "V3", *inv.O)
ROW, BLOCK, PAGE = 256, 64, 0x20000
RELOC = 0x1BA0000
QK_OUT, V_OUT, SCORE, ATTENDED = 0x5F0A00, 0x5F2200, 0x5F1AC0, 0x5EFD00


def slot(band):
    if band < 16:
        return 0
    if band == 16:
        return 4
    return band % 4


def region(base, size):
    if not size:
        return range(0)
    return range(base // inv.LINE * inv.LINE, base + size, inv.LINE)


def invalidate(tags, addresses):
    for address in addresses:
        i = inv.index(address)
        if tags.tags[i] == address:
            tags.tags[i] = None


def reader_indices(layer, live, *, auxiliaries=True):
    """Mandatory cache indices, after QKV and before any O CPU weight read.

    All the represented touches are to physical addresses outside the weight
    leases. Their order therefore cannot restore a stale weight tag.
    """
    if not 0 <= layer < 12 or not 1 <= live <= 128:
        raise ValueError("invalid layer or live length")
    low = 0x0FD3E0 + layer * PAGE
    high = (0x059420 + layer * PAGE if layer < 5
            else 0x509420 + (layer - 5) * PAGE)
    spans = [(base + h * BLOCK * ROW, rows * ROW)
             for base, rows in ((low, min(live, BLOCK)), (high, max(live - BLOCK, 0)))
             for h in range(8)]
    if auxiliaries:
        spans += [(QK_OUT, 16 * ROW), (V_OUT, 4 * ROW), (ATTENDED, 12 * ROW)]
        spans += [(SCORE + head * 128 * 4, live * 4) for head in range(3)]
    return {inv.index(address) for base, n in spans for address in region(base, n)}


def fingerprint(receipt, relocation=RELOC):
    """Validate the recorded L3 source, destination, join masks and O owners."""
    aligned = boundary.parts_at(boundary.aligned(relocate_l0=True)[3])
    if relocation % PAGE:
        raise ValueError("translation changes source page cuts")
    rows, seen = [], defaultdict(list)
    for stage in ("qkv", "o_pi"):
        timed = receipt[stage]["pi"] if stage == "qkv" else receipt[stage]
        prev = 0
        for e in timed:
            band = e["band"] + (20 if stage == "o_pi" else 0)
            size, offset = e["size"], e["offset"]
            cart = e["src"] - 0x10000000 + RELOC
            cut = (cart, offset, size)
            base = inv.SLOTS[slot(band)]
            length = e["length_at"] if stage == "qkv" else e["len"]
            if (cut not in aligned[NAMES[band]] or cut in seen[band]
                    or e["dst"] != base + offset
                    or (cart-relocation) % PAGE + size > PAGE
                    or not prev <= e["open"] <= length <= e["join"] <= e["idle"] <= e["clear"]):
                raise ValueError("invalid source cut, landing, or PI order")
            if stage == "o_pi":
                i = band - 20
                if e["clear"] > receipt["o"][i]["start"]:
                    raise ValueError("O read before joined transfer")
                if i >= 4 and e["open"] < receipt["o"][i-4]["end"]:
                    raise ValueError("O landing still live")
                if e["cache_lines"] != (48 if i in (4, 8) and not seen[band] else 0):
                    raise ValueError("unexpected measured maintenance")
            seen[band].append(cut)
            if bool(e["ready"]) != (len(seen[band]) == len(aligned[NAMES[band]])):
                raise ValueError("false full-band completion")
            if stage == "qkv":
                rows.append((band, offset, size, bool(e["ready"])))
            prev = e["clear"]
    if len(rows) != 24 or len(receipt["o_pi"]) != 13:
        raise ValueError("unexpected donor count")
    if [e["band"] for e in receipt["o"]] != list(range(12)):
        raise ValueError("unexpected output order")
    for band, name in enumerate(NAMES):
        if band in (0, 16):
            if len(aligned[name]) != 1 or seen[band]:
                raise ValueError("expected a single prelanded source")
        elif seen[band] != aligned[name]:
            raise ValueError(f"incomplete source {name}")
    qkv = receipt["qkv"]
    if (qkv["pi"][-1]["clear"] > qkv["total"]
            or qkv["v"][-1]["end"] > qkv["total"]
            or receipt["o"][-1]["end"] > receipt["after_qkv"]):
        raise ValueError("work escapes its owner phase")
    if "workers" in qkv:
        if [w["band"] for w in qkv["workers"]] != list(range(16)):
            raise ValueError("missing raw worker")
        joined = {e["band"]: e["clear"] for e in qkv["pi"] if e["ready"]}
        retired = 0
        for w in qkv["workers"]:
            transfer = qkv["pi"][w["seg"]]
            conflict = slot(transfer["band"]) == slot(w["band"])
            if (not max(retired, joined.get(w["band"], 0)) <= w["start"]
                    <= w["kick"] <= w["work_lo"] <= w["work_hi"]
                    <= w["join"] <= w["done"] <= w["reduce_end"]
                    or w["head_groups"] != (2 if conflict else 8)
                    or (transfer["open"] < w["reduce_end"] if conflict
                        else transfer["length_at"] > w["start"])):
                raise ValueError("raw worker or DMA lifetime conflict")
            retired = w["reduce_end"]
    return rows


def before_reader(rows, arm, prior=None, *, lifted=False):
    """Replay mandatory weight touches and QKV landing lifetimes.

    Unknown clean tags on entry cover every possible clean previous layer.
    Other addresses can evict these weight tags without restoring them.
    """
    tags = inv.Tags("unknown_clean")
    if prior is not None:
        tags.tags = prior.tags.copy()
    q0 = inv.LIFT if lifted else inv.SLOTS[0]
    pre = {0: frozenset(inv.lines(q0, "q4")),
           16: frozenset(region(inv.SLOTS[4], inv.CACHE))}
    for addresses in pre.values():
        invalidate(tags, addresses)
    owners = {q0: 0, inv.SLOTS[4]: 16}
    complete = {0, 16}
    pending = 0
    concurrent = arm == "c"

    def consume(band, group=None, groups=None):
        base = q0 if not band else inv.SLOTS[slot(band)]
        if owners.get(base) != band or band not in complete:
            raise ValueError("consumer before exclusive complete landing")
        addresses = (inv.lines(base, "q4") if group is None else
                     region(base + group * inv.GROUP, groups * inv.GROUP))
        # Repeated groups of one V owner use the same generation. Different
        # read segments do not share lines, so a same-address hit is stale.
        # A hit-invalidate excludes only these exact addresses. An unknown
        # tag at the same index can still hit a different later landing.
        if set(tags.consume(addresses)).difference(pre.get(band, ())):
            raise ValueError(f"stale QKV weight at {NAMES[band]}")
        if group is None or group + groups == 48:
            del owners[base]

    for seg, (band, offset, size, ready) in enumerate(rows):
        base = inv.SLOTS[slot(band)]
        v = 16 + seg // 6
        first = seg % 6 * 8
        conflict = concurrent and pending is not None and base == (
            q0 if not pending else inv.SLOTS[slot(pending)])

        def issue():
            if owners.setdefault(base, band) != band:
                raise ValueError("PI overwrites live QKV consumer")
            size_limit = inv.V if 16 <= band < 20 else inv.Q
            if (offset | size) % 64 or not 0 <= offset < offset + size <= size_limit:
                raise ValueError("wrong landing interval")

        if not conflict:
            issue()
        consume(v, first, 2 if conflict else 8)
        if concurrent and pending is not None:
            consume(pending)
        if conflict:
            issue()
            consume(v, first + 2, 6)
        if ready:
            complete.add(band)
        pending = band if ready and band < 16 else None
        if not concurrent:
            if not seg:
                consume(0)
            if pending is not None:
                consume(pending)
    if owners != {inv.SLOTS[0]: 20} or complete != set(range(21)) or concurrent and pending is not None:
        raise ValueError("QKV handoff incomplete")
    return tags


def output_masks(before, indices, *, kept=(4, 8)):
    """Minimum additional line visits in the compulsory-read model.

    Reset after each band to its actual new generation. A required visit is
    credited as maintained immediately before its first use.
    """
    tags = inv.Tags()
    tags.tags = before.tags.copy()
    for i in indices:
        tags.tags[i] = None
    extra = {}
    for i in range(12):
        base = inv.SLOTS[i % 4]
        ordered = inv.lines(base, "q4")
        if i in kept:
            invalidate(tags, ordered)
        # No credit for O raw/activation/stack traffic. Any such traffic
        # outside the landing can only shrink this conservative result.
        needed = tags.consume(ordered)
        if needed:
            extra[f"O{i}"] = [a-base for a in needed]
    return extra, tags


def score(measured, serial=None):
    regions = boundary.workspace()
    # Scores use the otherwise empty gap between the actual Q/K and V outputs.
    if not (QK_OUT+16*ROW+64 <= SCORE-64 < SCORE+3*128*4+64 <= V_OUT-64):
        raise ValueError("reader scores alias an output")
    current = boundary.current()
    aligned = boundary.aligned(relocate_l0=True)
    cuts = {name: [boundary.parts_at(row) for row in maps]
            for name, maps in (("current", current), ("aligned", aligned))}
    geometry = {}
    for name, table in cuts.items():
        geometry[name] = [{"layer": layer, "train_equal": all(
                                [(o, n) for _, o, n in row[k]] ==
                                [(o, n) for _, o, n in cuts["aligned"][3][k]]
                                for k in NAMES[:21]),
                            "o_cuts": sum(len(row[k]) for k in inv.O[1:]),
                            "different": [k for k in NAMES
                                          if [(o, n) for _, o, n in row[k]] !=
                                          [(o, n) for _, o, n in cuts["aligned"][3][k]]]}
                           for layer, row in enumerate(table)]
    result = {}
    q_only = {inv.index(a) for a in region(QK_OUT, 12*ROW)}
    for arm, receipt in measured["diagnostic"].items():
        rows = fingerprint(receipt)
        before = before_reader(rows, arm)
        required = []
        kv_only = []
        transitions = 0
        for live in range(1, 129):
            distinct = set()
            for layer in range(12):
                indices = reader_indices(layer, live)
                mask, after = output_masks(before, indices)
                next_before = before_reader(rows, arm, after, lifted=bool(layer % 2))
                next_indices = reader_indices((layer + 1) % 12, live)
                if output_masks(next_before, next_indices)[0] != output_masks(before, next_indices)[0]:
                    raise ValueError("stale state crossed clean layer entry")
                transitions += 1
                distinct.add(tuple((k, tuple(v)) for k, v in mask.items()))
            if len(distinct) != 1:
                raise ValueError("expected uniform cache color across layers")
            required.append(mask)
            kv_only.append(output_masks(before, reader_indices(3, live, auxiliaries=False))[0])
        _, tail = output_masks(before, reader_indices(3, 34))
        if any(not isinstance(t, int) for t in (measured["lease"]["land"], measured["lease"]["scratch"])):
            raise ValueError("missing measured claim")
        marked = [e["len"]-e["open"] for e in receipt["o_pi"] if e["cache_lines"]]
        unmarked = [e["len"]-e["open"] for e in receipt["o_pi"] if not e["cache_lines"] and not e["offset"]]
        result[arm] = dict(extra_by_live=required, kv_only_by_live=kv_only,
                           controls=dict(without_reader=output_masks(before, set())[0],
                                         q_only=output_masks(before, q_only)[0],
                                         without_o4_o8=output_masks(before, reader_indices(3, 34), kept=())[0]),
                           transitions_checked=transitions,
                           marked_open_to_len=marked, unmarked_open_to_len=unmarked,
                           terminal_weight_indices=sum(t is not None for t in tail.tags))
    shift = {}
    if serial is not None:
        full, reduced = (serial["diagnostic"][arm]["o_pi"] for arm in ("f", "r"))
        for a, b in zip(full, reduced, strict=True):
            keys = ("band", "offset", "size", "src", "dst")
            if any(a[k] != b[k] for k in keys):
                raise ValueError("unmatched serial O cuts")
            if a["cache_lines"] == 48 and not b["cache_lines"]:
                shift[f'O{a["band"]}'] = (a["len"]-a["open"]) - (b["len"]-b["open"])
    metrics = {"existing_o_tag_visits": 96, "existing_pre_tag_visits": 560,
               "vc_live_positions_checked": len(result)*12*128,
               "same_cut_saved_after_upload_count": measured["metrics"]["saved_after_upload"]}
    for arm, r in result.items():
        metrics[f"{arm}_max_extra_O0_visits"] = max(len(row.get("O0", [])) for row in r["extra_by_live"])
        metrics[f"{arm}_kv_only_max_extra_O0_visits"] = max(len(row.get("O0", [])) for row in r["kv_only_by_live"])
    if shift:
        metrics["full_o_mask_proxy_count_median"] = median(shift.values())
    return dict(metrics=metrics,
                runs=result, cart=geometry, workspace=regions,
                live_origin=1, row_bytes=ROW, cache_lines=512,
                lease=measured["lease"], hz=measured["hz"], full_mask_proxy_count=shift)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("score", type=Path)
    cli.add_argument("--serial", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    serial = json.loads(args.serial.read_text()) if args.serial else None
    result = score(json.loads(args.score.read_text()), serial)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
