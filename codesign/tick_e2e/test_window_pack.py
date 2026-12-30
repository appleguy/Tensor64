"""Exercise the allocator and replay the original placement inputs in place."""
import argparse
from collections import Counter
import json
from pathlib import Path
import unittest

if __package__:
    from .window_pack import NoPlacement, SearchLimit, pack, validate
else:
    from window_pack import NoPlacement, SearchLimit, pack, validate

CART = 0x10000000
# Guarded head, ordinary staged scratch and resident attention.
EXCLUDED = [(0x108007FC, 0x11B3BA04), (0x120001FC, 0x12010204),
            (0x122007FC, 0x12D94804)]


def obj(name, size, align=1, before=0, after=0, **extra):
    return dict(id=name, size=size, alignment=align, guard_before=before,
                guard_after=after, **extra)


def window(name, start, end):
    return dict(id=name, start=start, end=end)


class Geometry(unittest.TestCase):
    def test_guards_alignment_and_exclusions(self):
        windows = [window("a", 0, 30), window("b", 31, 60)]
        exclusions = [(0, 2), (1, 3), (11, 15)]
        objects = [obj("one", 4, 3, 2, 1, windows=["a"]),
                   obj("two", 5, 7, 1, 3, windows=["b"])]
        assignment = pack(objects, windows, exclusions)
        self.assertEqual(assignment, {"one": 6, "two": 35})
        for bad in [{"one": 3, "two": 35}, {"one": 9, "two": 35},
                    {"one": 6, "two": 42, "extra": 0}, {"one": 6, "two": 36},
                    {"one": 6}, {"one": 18, "two": 56}]:
            with self.assertRaises(ValueError):
                validate(objects, windows, exclusions, bad)

    def test_tick_mixed_sizes_use_the_actual_last_payload_tail(self):
        from codesign.tick_e2e.joint_placement import aligned_pack
        objects = [obj("wide", 7, 8, 1, 1), obj("narrow", 6, 8, 1, 1)]
        assignment = aligned_pack(objects, [window("a", 0, 24)], (), states=20)
        self.assertEqual(assignment, {"narrow": 8, "wide": 16})
        with self.assertRaises(NoPlacement):
            aligned_pack(objects, [window("a", 0, 23)], (), states=20)

    def test_backtracking(self):
        windows = [window("a", 0, 10), window("b", 20, 30)]
        objects = [obj(str(i), n) for i, n in enumerate([6, 5, 3, 2, 2, 2])]
        validate(objects, windows, [], pack(objects, windows, []))
        with self.assertRaises(SearchLimit):
            pack(objects, windows, [], max_states=5)
        with self.assertRaises(NoPlacement):
            pack([obj("too wide", 11)], windows, [])
        with self.assertRaises(NoPlacement):
            pack([obj("a", 6, windows=["a"]), obj("b", 6, windows=["a"])], windows, [])

    def test_boundaries(self):
        adjacent = [window("a", 0, 4), window("b", 4, 8)]
        with self.assertRaises(NoPlacement):
            pack([obj("a", 5)], adjacent, [])
        with self.assertRaises(ValueError):
            validate([obj("a", 2, after=1), obj("b", 2, before=1)],
                     adjacent, [], {"a": 0, "b": 1})
        with self.assertRaises(ValueError):
            pack([], [window("a", 0, 4), window("b", 3, 8)], [])
        self.assertEqual(pack([], adjacent, []), {})
        self.assertEqual(pack([obj("a", 2, before=1, after=1)], adjacent, [],
                              max_states=2), {"a": 1})

    def test_optional_proposal_preserves_verified_quota_and_falls_back(self):
        from codesign.tick_e2e.joint_placement import Pool, solve

        pools = [Pool("a", 8, 8, 4, 4, (20, 10))]
        windows = [window("main", 0, 40)]
        seed = ((0,), {})
        quota, baseline, _ = solve(pools, seed, windows, [])
        reversed_layout = {key: addr for key, addr in zip(baseline, reversed(baseline.values()))}
        improved_quota, addresses, audit = solve(
            pools, seed, windows, [], propose_gap=lambda *_: reversed_layout)
        self.assertEqual((improved_quota, addresses), (quota, reversed_layout))
        self.assertEqual((audit["proposal_calls"], audit["selected_proposals"]), (1, 1))
        for proposal in (None, dict.fromkeys(baseline, 8)):
            q, fallback, audit = solve(pools, seed, windows, [], propose_gap=lambda *_: proposal)
            self.assertEqual((q, fallback), (quota, baseline))
            self.assertEqual((audit["proposal_calls"], audit["selected_proposals"]), (1, 0))
        q, same, audit = solve(pools, (quota, baseline), windows, [],
                               propose_gap=lambda *_: self.fail("equal-value seed was repacked"))
        self.assertEqual((q, same), (quota, baseline))
        self.assertEqual((audit["proposal_calls"], audit["selected_proposals"]), (0, 0))


def certify(objects, windows, exclusions, values):
    from codesign.event_sim.v8_ds4_placement import fits

    validate(objects, windows, exclusions, values)
    # Cross-check every occupied span with the DS4 range predicate.
    allowed = [(w["start"], w["end"]) for w in windows]
    for item in objects:
        before, after, size = (item[k] for k in ("guard_before", "guard_after", "size"))
        assert fits(values[item["id"]]-before, before+size+after, allowed, exclusions)


def deployed(path):
    from resident_expert_build import WINDOWS, ranges

    data = json.loads(path.read_text())
    offsets = list(ranges())
    assert len(offsets) == len(data["placements"]) == 30
    assert [list(w[:2]) for w in WINDOWS] == data["windows"]
    windows = [window(f"w{i}", CART+lo, CART+hi) for i, (lo, hi, _) in enumerate(WINDOWS)]
    sizes = Counter()
    measured = {}
    original = []
    for base, row in zip(offsets, data["placements"], strict=True):
        name = f'layer{row["layer"]}.expert{row["expert"]}'
        assert row["guards"][0] == base-4 and row["slot"][0] == base-2048
        end = base
        for band in row["bands"]:
            assert band["cart_offset"] == end
            assert band["pi_bytes"] == 512*band["sectors"] >= band["valid_bytes"]
            end += band["pi_bytes"]
        size = end - base
        sizes[size] += 1
        assert row["guards"][1] == row["slot"][1]
        original.append(obj(name, row["guards"][1] - base, 2048, 4, 4))
        measured[name] = CART + base
        assert size <= original[-1]["size"]
    assert sizes == {784384: 18, 686080: 12}
    certify(original, windows, EXCLUDED, measured)
    repacked = pack(original, windows, EXCLUDED)
    certify(original, windows, EXCLUDED, repacked)

    # Generic shape slots reserve capacity. Only Console's live policy can
    # bind an expert to an available slot after its selection is published.
    mixed = [obj(f"{shape}-{i:02}", size, 2048, 4, 4)
             for shape, size, count in (("half", max(sizes), 18), ("q4", min(sizes), 14))
             for i in range(count)]
    placed = pack(mixed, windows, EXCLUDED)
    certify(mixed, windows, EXCLUDED, placed)
    return dict(
        cases={
            "original": dict(objects=original, assignments=measured,
                             solver_assignments=repacked),
            "mixed": dict(objects=mixed, assignments=placed),
        },
        windows=windows, exclusions=EXCLUDED,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("placement", type=Path)
    parser.add_argument("--emit", action="store_true", help="print checked inputs and assignments as JSON")
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Geometry)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise SystemExit(1)
    result = deployed(args.placement)
    if args.emit:
        print(json.dumps(result, indent=2))
        return
    print("Original 30 guarded addresses verified and repacked.")
    print("Mixed 18 HALF + 14 Q4 guarded payloads verified.")
    case = result["cases"]["mixed"]
    for w in result["windows"]:
        members = [o for o in case["objects"]
                   if w["start"] <= case["assignments"][o["id"]] < w["end"]]
        counts = dict(Counter(o["id"].split("-")[0] for o in members))
        end = max(case["assignments"][o["id"]] + o["size"] + o["guard_after"] for o in members)
        print(w["id"], counts, f"guarded end {end:#010x}")


if __name__ == "__main__":
    main()

# Codex GPT-6.2 Sol · 01a2bfff-4f15-7981-bd5b-7fcc6dfe70c3 · trial-r79
