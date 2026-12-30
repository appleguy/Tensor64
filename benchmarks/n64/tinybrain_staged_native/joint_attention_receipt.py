"""TBJA and TBJQ use primary fixed slots and two resident attention landings."""
import re

try:
    from tinybrain_joint_placement_log import validate_placed
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path
    validate_placed = run_path(str(Path(__file__).with_name("joint_placement_receipt.py")))["validate_placed"]


# Both links emit placement.json with the original fixed policy. The TBJP
# diagnostic default instead moves a Q4 slot from layer 2 to layer 4.
PLACE_PIN = "4f7b33b460d80efc6c91247aa91dc00bf5baf25158146604218d5232e9fd49ef"
FIELDS = ("i", "matrices", "pi", "overlap", "join", "use", "release",
          "slot0", "slot1", "bytes", "wait", "span")
ATPI = re.compile("ATPI" + "".join(f",{key}=([0-9]+)" for key in FIELDS))


def validate(lines, *, physical=True, active):
    tag, build = ("TBJA", "tbja29") if active else ("TBJQ", "tbjq29")
    return validate_attention(lines, physical=physical, active=active, tag=tag, build=build)


def _handoff_count(edges, active, landings):
    """Count only the linked Q→K, K→V and V→O edges. ATPI itself has no role IDs."""
    if not isinstance(edges, (tuple, list)):
        raise ValueError("expected linked attention handoff rows")
    if edges and (not active or landings != 2):
        raise ValueError("attention handoffs require active paired PI")
    seen = set()
    for edge in edges:
        if not isinstance(edge, (tuple, list)) or len(edge) != 3:
            raise ValueError("expected layer and two attention roles")
        layer, prior, successor = edge
        if (any(type(x) is not int for x in (layer, prior, successor))
                or not 0 <= layer < 12 or (prior, successor) not in ((0, 1), (1, 2), (2, 3))
                or (layer, prior) in seen):
            raise ValueError("invalid or duplicate linked attention handoff")
        seen.add((layer, prior))
    return len(seen)


def validate_attention(lines, *, physical, active, tag, build, listed=False, landings=2,
                       attention_handoffs=(), prompt=23, tiles=(), placement_pin=None, head_early=True,
                       transition=False, head_grants=None, decision_cap=None):
    """Validate the registered guarded placement and attention schedule."""
    handoffs = _handoff_count(attention_handoffs, active, landings)
    if isinstance(lines, str):
        lines = lines.splitlines()
    rows = [s.strip() for s in lines if s.startswith("TB") and s[4:5] == ","]
    first = next((i for i, row in enumerate(rows) if row.startswith(f"{tag},ATPI,")), -1)
    end = len(rows)-3
    if (not 0 < first < end or not rows[first-1].startswith(f"{tag},JOINT,")
            or not rows[end].startswith(f"{tag},IDS,")):
        raise ValueError(f"{tag} needs ATPI rows between JOINT and IDS")
    result = validate_placed(rows[:first]+rows[end:], physical=physical, tag=tag, build=build,
                             pin=PLACE_PIN if placement_pin is None else placement_pin,
                             exchange=(), prompt=prompt, tiles=tiles, listed=listed,
                             head_grants=landings if head_grants is None else head_grants, head_early=head_early, transition=transition, decision_cap=decision_cap)
    phases = result["phases"][1:]
    if end-first != len(phases):
        raise ValueError(f"{tag} missing or extra ATPI phase")
    for phase, row in zip(phases, rows[first:end]):
        match = ATPI.fullmatch(row[5:]) if row.startswith(tag+",") else None
        if not match:
            raise ValueError(f"{tag} malformed ATPI")
        values = tuple(map(int, match.groups()))
        i = phase["i"]
        op = phase["operators"]["attention"]
        resident = phase["resident_attention"]
        # Each layer restarts at slot zero for Q/K/V/O (12/4/4/12).
        # The cold fill path remains in OP3 and contributes no ATPI actions.
        hits = resident["hits"]
        # The non-predicting tile fills K and V only in the final layer.
        # The next tile hits 11 complete layers plus those two matrices.
        tiled = i == 1 and bool(tiles)
        matrices = 48 if i > 1 else 46 if tiled else 0
        alternate = hits//2 if landings == 2 and not transition else 0
        overlap = hits-matrices if active and landings == 2 else 0
        if i > 1:
            overlap += handoffs
        expected = (i, matrices, hits, overlap, hits, hits, hits,
                    hits-alternate, alternate, resident["hit_bytes"])
        if values[:-2] != expected or op["reads"] != (744 if tiled else 384) or op["copy"]:
            raise ValueError(f"{tag} phase {i} attention schedule or demand mismatch")
        wait, span = values[-2:]
        # Wait is already in the PI rail. Span includes intervening compute.
        # During tiled prefill OP3 also pays cold PI outside hot spans.
        if ((not hits and (wait or span)) or
                (hits and not (0 < wait <= op["pi"] and wait <= span <= op["wall"])) or
                (hits and not tiled and op["pi"] > span)):
            raise ValueError(f"{tag} phase {i} inconsistent attention timing")
        phase["atpi"] = dict(zip(FIELDS, values))
    return result


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79
