"""Check the ordered QKV projection boundary and a static alternative cart map.

Only byte ownership and the existing b01 calendar are evaluated. The alternate
layout does not assign timings to new W8, PI or output-projection statements.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from . import v6_projection as proj
from . import v6_qkv_invalidate as inv


def key(role, band):
    return role.upper() + str(band)


def parts_at(origins):
    """Split each actual cart interval and place larger parts first."""
    result = {}
    for name, src in origins.items():
        n = inv.V if name.startswith("V") else inv.Q
        pieces = proj.pi_cuts(src, n, proj.PAGE, cap=65536)
        result[name] = sorted([(a, a-src, size) for a, size in pieces], key=lambda p: -p[2])
    return result


def current():
    proj.plan()
    return [{key(role, b): min(s for s, _ in parts)
             for role, b, parts in proj.parts(i)} for i in range(12)]


def aligned(*, relocate_l0=False):
    """Use a six-page stride for Q0 through O3. Fill O4–11 out of line.

    Keep the controller and optionally L0 exceptions in place.
    Five pages hold 23 Q4 bands, two hold nine. Leave the first K2 untouched.
    """
    result = []
    base = current()[0]
    start = (proj.AFTER_PROGRAM + proj.PAGE - 1) // proj.PAGE * proj.PAGE if relocate_l0 else proj.START
    tail = start + 12*6*proj.PAGE
    extra = []
    if relocate_l0:
        # Place 14 in the reclaimed low range and 3 after the controller.
        extra.extend(proj.RETAIN_END + j*inv.Q for j in range(9))
        extra.extend(proj.RETAIN_END + 2*proj.PAGE + j*inv.Q for j in range(5))
        extra.extend(proj.AFTER_PROGRAM + j*inv.Q for j in range(3))
    for pages, n in [(5, 23)]*2 + [(2, 9)]*(3 if relocate_l0 else 5):
        extra.extend(tail + j*inv.Q for j in range(n))
        tail += pages * proj.PAGE
    if tail != proj.K2:
        raise ValueError("unmatched K2 boundary")
    extra.extend(tail + j*inv.Q for j in range(0 if relocate_l0 else 1, 6))
    for i in range(12):
        a = start + i*6*proj.PAGE
        row = {}
        for kind, count in proj.ROWS:
            for j in range(count):
                name = key(kind, j)
                row[name] = (extra[8*i+j-4] if kind == "o" and j >= 4
                             else base[name] if not i and not relocate_l0 else a)
                a += inv.V if kind == "v" else inv.Q
        result.append(row)
    return result


def guest(source):
    inv.validate_plan(source)
    names = [*inv.QK, "V0", "V1", "V2", "V3", "O0"]
    result = {name: [] for name in names}
    for b, addr, off, size in re.findall(r"P\((\w+),([0-9a-f]+),(\d+),(\w+)\)", source):
        n = int(size) if size.isdecimal() else {"Q_BYTES": inv.Q, "V_BYTES": inv.V}[size]
        result[names[int(b)] if b.isdecimal() else b].append((int(addr, 16), int(off), n))
    if sum(map(len, result.values())) != 26 or any(not value for value in result.values()):
        raise ValueError("malformed train cuts")
    return result


def check_map(origins, template):
    spans = []
    table = []
    counts = Counter()
    for i, packet in enumerate(origins):
        row = parts_at(packet)
        if set(row) != set(template) | set(inv.O):
            raise ValueError("incomplete layer")
        for name, cuts in row.items():
            counts[name[0]] += len(cuts)
            for a, off, n in cuts:
                if (a < proj.RETAIN_END or a+n > proj.END or
                        a < proj.AFTER_PROGRAM and a+n > proj.PROGRAM[0] or
                        (a | off | n) % 64 or a % proj.PAGE + n > proj.PAGE):
                    raise ValueError("cart conflict or alignment")
                spans.append((a, a+n))
        delta = packet["Q0"] - template["Q0"][0][0]
        translated = all(row[name] == [(a+delta, off, n) for a, off, n in cuts]
                         for name, cuts in template.items()) and delta % proj.PAGE == 0
        table.append(dict(layer=i, common_translation=translated, delta=delta,
                          train_lens=sum(len(row[k]) for k in template if k not in ("Q0", "V0")),
                          split={k: [[off,n] for _,off,n in seq] for k,seq in row.items()
                                 if len(seq)>1}, origins=packet))
    spans.sort()
    if (len(table) != 12 or sum(b-a for a,b in spans) != 12*proj.LAYER
            or any(end > start for (_, end), (start, _) in zip(spans, spans[1:]))):
        raise ValueError("overlapping or incomplete packet cover")
    return dict(layers=table, counts=counts, end=spans[-1][1],
                spare=proj.END-spans[-1][1], total_lens=sum(counts.values()))


def workspace():
    """Prospective physical bytes under the .118 cap after 43 to 2 retirement."""
    regions = {f"slot{i}": (base-64, base+(inv.Q if not i else inv.V)+64)
               for i, base in enumerate(inv.SLOTS)}
    regions.update(
        kv_low=(0x0fd3e0, 0x27d3e0), kv_upper_0=(0x059420, 0x0f9420),
        active_rows=(0x04cfe0, 0x058020), norm_router=(0x38ca40, 0x477640),
        stage_b=(0x4b8700, 0x4d2100), prep_and_pairs=(0x4d2100, 0x507ec0),
        kv_upper_5=(0x509420, 0x5e9420), phases=(0x5ea000, 0x5ed000),
        vmap=(0x5ee000, 0x5ee000+0x1d00+3072+64),
        qk_out=(0x5f0a00, 0x5f0a00+16*384), v_out=(0x5f2200, 0x5f2200+4*384),
        raw=(0x5f2d60, 0x5f2d60+24*96), head0=(0x600000, 0x613b80),
        head1=(0x620000, 0x633b80), hint=(0x680000, 0x6b31c0),
        lifted_q0=(inv.LIFT-64, inv.LIFT+inv.Q+64))
    spans = sorted(regions.values())
    if any(b>c for (_,b),(c,_) in zip(spans,spans[1:])):
        raise ValueError("overlapping live payloads")
    return regions


def audit(trace, template):
    low = check_map(current(), template)
    alt = check_map(aligned(), template)
    full = check_map(aligned(relocate_l0=True), template)
    arrivals = inv.witness(trace)
    rows = [[] for _ in arrivals]
    for lo, hi, _, label in trace["spans"]:
        match = re.fullmatch(r"L(\d+) (.*)", label)
        if match:
            rows[int(match[1])].append((int(lo), int(hi), match[2]))
    for layer, events, entry in zip(low["layers"], rows, arrivals, strict=True):
        i = layer["layer"]
        issues = {}
        joins = {}
        used = {}
        cut = parts_at(layer["origins"])
        active = None
        for lo, hi, label in events:
            match = re.fullmatch(
                r"([QKVO]\d+) part \d+/\d+ · (slot \d+|reserved landing 0x641f00)\+(\d+) · (\d+) B (issue|join)", label)
            if match:
                name, slot, off, n, phase = match.groups()
                piece = name, slot, off, n
                if phase == "issue":
                    if active is not None:
                        raise ValueError("concurrent PI openings")
                    active = piece
                    if (slot != f"slot {list(cut).index(name)%4}"
                            and (name != "V0" or slot != "reserved landing 0x641f00")):
                        raise ValueError("unexpected logical slot")
                    issues.setdefault(name, []).append((lo, int(off), int(n)))
                else:
                    if active != piece:
                        raise ValueError("join without matching PI")
                    active = None
                    joins[name] = hi
            if label.startswith("V0 ") and "W8 issue through clear" in label:
                if int(label.split(" · ")[1], 0) != cut["V0"][-1][0]:
                    raise ValueError("wrong W8 source")
                layer["w8_join"] = hi
            if re.match(r"O\d+ × row 0 ", label):
                used[label.split()[0]] = (lo, hi)
            if label == "shared Q/K preparation":
                layer["prep_end"] = hi
        if active is not None:
            raise ValueError("unfinished PI at layer boundary")
        for name, seq in cut.items():
            if name == "Q0" and entry["lifted"]:
                seq = []
            if name == "V0" and entry["w8"]:
                seq = seq[:-1]  # V0 suffix already observed under W8
            if [(off, n) for _, off, n in issues.get(name, [])] != [(off, n) for _, off, n in seq]:
                raise ValueError(f"L{i} unmatched {name} issue")
        for j, name in enumerate(inv.O):
            if joins[name] > used[name][0] or (j >= 4 and issues[name][0][0] < used[inv.O[j-4]][1]):
                raise ValueError("premature O access or slot rollover")
        at = issues["Q1"][0][0]
        layer.update(entry)
        layer.update(q1_issue=at, o0_join=joins["O0"], o1_issue=issues["O1"][0][0],
                     o0_read=used["O0"], o11_retire=used["O11"][1])
        if layer["o1_issue"] != layer["o0_join"]:
            raise ValueError("unaccounted O1 bridge")
        layer["direct"] = (layer["common_translation"] and entry["w8"] == inv.V
                           and not entry["lifted"] and layer["prep_end"] <= joins["Q0"] == at
                           and layer["w8_join"] <= at)
        if layer["direct"]:
            layer["matched_count"] = joins["O0"]-at
    direct = [r["layer"] for r in low["layers"] if r["direct"]]
    matches = [r["layer"] for r in alt["layers"] if r["common_translation"]]
    metrics = dict(direct_layers=len(direct), proposed_cut_matches=len(matches),
                   low_lens=low["total_lens"], proposed_lens=alt["total_lens"],
                   low_o_lens=low["counts"]["O"], proposed_o_lens=alt["counts"]["O"],
                   proposed_free_tail=alt["spare"], relocated_lens=full["total_lens"],
                   relocated_cut_matches=sum(r["common_translation"] for r in full["layers"]),
                   timed_reference_lines=inv.score()["metrics"]["timed_reference_lines"],
                   extra_w8_bytes=sum(inv.V-r["w8"] for r in arrivals[1:]))
    for r in low["layers"]:
        if r["direct"]:
            metrics[f"low_l{r['layer']}_count"] = r["matched_count"]
    return dict(metrics=metrics, low=low, proposed=alt, relocated=full,
                prospective_43_to_2=workspace(), direct=direct,
                proposed_cut_matches=matches, unit="physical cart byte offsets, existing Count",
                scope="b01 low signed decode only. Proposed placement has no assigned timing.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(json.loads(args.trace.read_text()), guest(args.plan.read_text())), indent=2))


if __name__ == "__main__":
    main()


# Author · paired_capture · Codex GPT-6 · 01a2bb5d-14c9-7f92-932d-752994d74ae0 · trial-dlq.12.45.24.226
