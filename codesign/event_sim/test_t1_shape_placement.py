"""T1 tests exercise shared placement and the production reader's compiled slots."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

from .t1_shape_placement import describe, evaluate, pins, solve, score_disjoint
from .t1_cached_traffic import declared_fanout
from .t1_traffic import EXPERTS, LAYERS, TOP_K

READER = Path(__file__).resolve().parents[2] / "benchmarks/n64/tinybrain_staged_native"


BINDING = dict(alignment=2048, guard_before=4, guard_after=4)
GRANT = dict(address_space="cart_pi_absolute", publication="prefill_once_through_stop",
             exclusions=[], windows=[[0x10000000, 0x10000000+34*688128+4]])


def trace():
    def packets(n, cols=768):
        valid = 8 * (cols // 256) * 1184
        return [dict(row_start=0, count=n, rows=64, cols=cols, valid_bytes=valid,
                     padded_bytes=(valid+511)//512*512)]
    layout = dict(sector_bytes=512, embedding=dict(tiles_per_row=3, tile_bytes=1184),
                  per_layer=dict(q=packets(12), k=packets(4), v=packets(4), o=packets(12)),
                  per_expert=dict(gate=packets(8), up=packets(8), down=packets(12, 512)),
                  head=packets(1))
    return dict(cached=True, candidate_layout=layout, comparator_zhash="fixture",
                kv_cache=dict(kind="DynamicCache", key="torch.float32", value="torch.float32", pruning=False),
                compact_tied="q4_K", records=[dict(id="a", prompt_ids=[1], ids=[2, 3], end="eos")],
                decisions={"a": [dict(position=i, input_id=i+1, output_id=i+2, kv_before=i,
                                     kv_after=i+1) for i in range(2)]},
                routes={"a": [[[3, 2, 1, 0] for _ in range(LAYERS)] for _ in range(2)]})


def control():
    return dict(layers=[dict(layer=i, slots=[0, 1] if i<4 else [0, 1, 2]) for i in range(LAYERS)])


class RetentionTest(unittest.TestCase):
    def test_prefixes_and_actual_bytes(self):
        t = trace()
        d = evaluate(t, BINDING, GRANT, control())
        for key, n in (("control", 32), ("planned", 34)):
            r = d[key]
            self.assertEqual((r["slots"], r["hits"]), (n, n))
            self.assertEqual(r["prefill_sd"], 48*686080)
            self.assertEqual(r["expert_pi"], 96*686080)
            self.assertEqual(r["decode_sd"], (48-n)*686080)
        def counts(row):
            return [b-a for a, b in zip(row["starts"], row["starts"][1:])]
        old, new = counts(d["control"]), counts(d["planned"])
        self.assertTrue(all(a <= b for a, b in zip(old, new)))
        self.assertNotEqual(new, counts(d["unseeded"]))

    def test_tail_guard_must_fit(self):
        lo, hi = GRANT["windows"][0]
        reader, _, _ = solve(describe(trace(), BINDING), dict(GRANT, windows=[[lo, hi-1]]))
        self.assertEqual(len(reader.slots), 33)

    def test_emitted_c_reader(self):
        with TemporaryDirectory(prefix="t1-headers-", dir=Path.cwd()) as work:
            header = Path(work)/"placement.inc"
            result = evaluate(trace(), BINDING, GRANT, control(), header=header)["planned"]
            self.check_header(header, result, trace())

    def test_fanout_is_not_a_cap_on_resident_experts(self):
        for count in (2, 3):
            with self.subTest(fanout=count), TemporaryDirectory(dir=Path.cwd()) as work:
                t = trace()
                t["adaptation"] = {"fanout": count}
                t["records"][0]["prompt_ids"] = [7, 1]
                for i, decision in enumerate(t["decisions"]["a"]):
                    decision.update(position=i+1, kv_after=i+2, kv_before=2 if i else 0)
                t["routes"]["a"] = [[list(range(offset, offset+count)) for _ in range(LAYERS)]
                                    for offset in (0, count, 2)]
                header = Path(work) / "placement.inc"
                d = evaluate(t, BINDING, GRANT, control(), header=header)
                self.assertEqual(d["top_k"], count)
                self.assertEqual(d["planned"]["slots"], 34)
                self.assertEqual(d["planned"]["hits"], 10)
                self.check_header(header, d["planned"], t)
                t["adaptation"]["fanout"] = 4
                with self.assertRaises(ValueError):
                    evaluate(t, BINDING, GRANT, control())

    def test_same_mean_different_layer_widths(self):
        with TemporaryDirectory(dir=Path.cwd()) as work:
            header = Path(work) / "placement.inc"
            t = trace()
            emitted = []
            for widths in ([2, 4] * 6, [4, 2] * 6):
                t["adaptation"] = dict(layer_fanout=widths, fanout=3)
                t["routes"]["a"] = [[list(range(n)) for n in widths] for _ in range(2)]
                d = evaluate(t, BINDING, GRANT, control(), header=header)
                self.assertEqual(tuple(widths), d["layer_fanout"])
                self.assertEqual((d["mean_fanout"], d["top_k"]), (3, 4))
                self.assertEqual(d["planned"]["prefill_sd"], 36*686080)
                self.check_header(header, d["planned"], t)
                emitted.append(header.read_text())
            self.assertNotEqual(*emitted)
            t["adaptation"]["layer_fanout"] = [3]*12
            with self.assertRaises(ValueError):
                evaluate(t, BINDING, GRANT, control())

    @staticmethod
    def check_header(header, result, source=None):
        """Exercise the emitted slot address functions and the guest fanout policy.

        The optional original trace supplies only prompt lengths and raw routes.
        Expert identities, hits and traffic are derived independently in C.
        """
        with TemporaryDirectory(prefix="t1-reader-", dir=Path.cwd()) as work:
            binary = Path(work)/"test"
            code=r"""
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include "placement_policy.inc"
""" + header.read_text() + r"""
/* This T1 binding shares the packed v6 reader's 24-expert fanout ABI. */
_Static_assert(NEXPERTS == 24, "changed placement policy required");
static unsigned next(void) {
    unsigned n;
    assert(scanf("%u", &n) == 1);
    return n;
}
int main(void) {
    unsigned lo,hi,n,start,addr;
    for (unsigned i=0;i<MRP_LAYERS;i++) {
        assert(mrp_slice(i,&start,&n));
        for(unsigned j=start;j<start+n;j++) {
            assert(mrp_guard_span(j,&lo,&hi));
            unsigned off=0;
            for(unsigned b=0;b<28;b++) {
                unsigned bytes=b<16 ? 28672 : 18944;
                assert(mrp_source(j,off,bytes,&addr));
                assert(addr==lo+4+off);
                off+=bytes;
            }
            assert(lo+4+off+4==hi && !mrp_source(j,off,1,&addr));
            printf("%u %u\n",i,lo+4);
        }
    }
    for (unsigned cases = next(); cases; --cases) {
        unsigned prompt = next(), steps = next();
        uint8_t pins[MRP_STORAGE];
        assert(prompt > 0);
        for (unsigned step = 0; step <= steps; ++step) {
            unsigned fan[MRP_LAYERS][NEXPERTS] = {{0}};
            unsigned hits = 0, sd = 0, pi = 0;
            for (unsigned t = 0; t < (step ? 1 : prompt); ++t)
                for (unsigned layer = 0; layer < MRP_LAYERS; ++layer)
#ifdef MRP_LAYER_FANOUT
                    for (unsigned rank = 0; rank < mr_fanout[layer]; ++rank) {
#else
                    for (unsigned rank = 0; rank < TOPK; ++rank) {
#endif
                        unsigned e = next();
                        assert(e < NEXPERTS);
                        ++fan[layer][e];
                    }
            for (unsigned layer = 0; layer < MRP_LAYERS; ++layer) {
                assert(mrp_slice(layer, &start, &n));
                if (!step) mr_choose(fan[layer], NULL, pins + start, n);
                for (unsigned e = 0; e < NEXPERTS; ++e) {
                    if (!fan[layer][e]) continue;
                    unsigned j = start;
                    while (j < start + n && pins[j] != e) ++j;
                    bool resident = j < start + n;
                    if (step && resident) ++hits;
                    unsigned off = 0;
                    for (unsigned b = 0; b < 28; ++b) {
                        unsigned bytes = b < 16 ? 28672 : 18944;
                        if (resident) assert(mrp_source(j, off, bytes, &addr));
                        pi += bytes;
                        if (!step || !resident) sd += bytes;
                        off += bytes;
                    }
                }
            }
            printf("%u %u %u\n", hits, sd, pi);
        }
    }
    return 0;
}
"""
            fanout = declared_fanout(source) if source is not None else TOP_K
            subprocess.run(["cc", "-std=c11", "-I", READER, f"-DNEXPERTS={EXPERTS}",
                            f"-DTOPK={fanout}", "-x", "c", "-", "-o", binary],
                           input=code, text=True, check=True)
            records = source["records"] if source is not None else []
            words = [len(records)]
            for record in records:
                words.extend([len(record["prompt_ids"]), len(record["ids"]) - 1])
                for layers in source["routes"][record["id"]]:
                    for rank in layers:
                        words.extend(rank)
            actual = subprocess.check_output(
                [binary], input=" ".join(map(str, words)), text=True).splitlines()
        expected = [f'{i} {result["addresses"][j]}'
                    for i, (a, b) in enumerate(zip(result["starts"], result["starts"][1:]))
                    for j in range(a, b)]
        if actual[:len(expected)] != expected:
            raise AssertionError("C reader differs from planned layer and address")
        phases = iter(actual[len(expected):])
        for record in records:
            case = result["cases"][record["id"]]
            total_pi = 0
            for hits, sd in zip([0, *case["hits"]], [case["prefill_sd"], *case["decode_sd"]],
                                strict = True):
                got_hits, got_sd, pi = map(int, next(phases).split())
                if (got_hits, got_sd) != (hits, sd):
                    raise AssertionError(f"{record['id']} guest placement changed expert demand")
                total_pi += pi
            if total_pi != case["expert_pi"]:
                raise AssertionError(f"{record['id']} guest PI demand changed")
        if next(phases, None) is not None:
            raise AssertionError("extra guest phase")

    def test_only_prefill_can_select_and_only_observed_ids_bind(self):
        t = trace()
        model = describe(t, BINDING)
        reader, _, _ = solve(model, GRANT)
        row = t["routes"]["a"][0]
        chosen = pins([row], reader)
        self.assertEqual({e for i, e in chosen if i == 0}, {0, 1, 2})
        row[0] = [6, 5, 4, 3]
        self.assertEqual({e for i, e in pins([row, t["routes"]["a"][1]], reader) if i == 0}, {3, 0, 1})
        t["routes"]["a"][1] = [[9, 8, 7, 6] for _ in range(LAYERS)]
        r = evaluate(t, BINDING, GRANT, control())["planned"]
        self.assertEqual(r["hits"], 0)

    def test_truncated_or_relabelled_expert(self):
        for field, value in (("row_start", 1), ("count", 7), ("padded_bytes", 29184),
                            ("valid_bytes", 28415), ("cols", 512)):
            t = trace()
            t["candidate_layout"]["per_expert"]["up"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                describe(t, BINDING)

    def test_bad_route_or_grant(self):
        t = trace()
        t["routes"]["a"][1][0] = [0, 1, 2, 2]
        with self.assertRaises(ValueError):
            evaluate(t, BINDING, GRANT, control())
        with self.assertRaises(ValueError):
            solve(describe(t, BINDING), dict(GRANT, address_space="rdram"))

    def test_stop_at_prefill(self):
        t = trace()
        for key in ("decisions", "routes"):
            t[key]["a"].pop()
        t["records"][0]["ids"].pop()
        result = evaluate(t, BINDING, GRANT, control())["planned"]
        self.assertEqual((result["decode_steps"], result["peak_sd"], result["hits"]), (0, 0, 0))
        self.assertEqual(result["prefill_sd"], result["expert_pi"])

    def test_resident_dense_bands_do_not_consume_candidate_budget(self):
        # More than 16 expert-sized objects overlap the dense reservations.
        # Every legal remainder must still be considered with the default budget.
        t = trace()
        t["candidate_layout"]["head"] = [
            dict(row_start=0, rows=64, count=128, padded_bytes=28672,
                 valid_bytes=28416, cols=768)]
        pools = dict(head=[0x14000000, 0x14400000], attention=[0x15000000, 0x15c00000])
        grant = dict(GRANT, dense_windows=pools)
        d = evaluate(t, BINDING, grant, control())
        self.assertEqual(d["planned"]["slots"], 36)
        self.assertEqual(d["planned"]["status"], "optimal_prefix_model")
        for region in d["dense"].values():
            for addr in d["planned"]["addresses"]:
                self.assertTrue(addr - 4 >= region["end_with_guard"]
                                or addr + 686080 + 4 <= region["base"] - 4)
        pools["head"][1] = pools["head"][0] + 2048 + 128 * 28672 + 3
        with self.assertRaises(ValueError):
            evaluate(t, BINDING, grant, control())

    def test_disjoint_choices_have_equal_capacity(self):
        t = trace()
        t["records"].append(dict(t["records"][0], id="b"))
        t["routes"]["b"] = [t["routes"]["a"][0], [[4, 5, 6, 7] for _ in range(LAYERS)]]
        t["decisions"]["b"] = t["decisions"]["a"]
        d = evaluate(t, BINDING, GRANT, control(), crossfit=True)
        self.assertEqual([f["slots"] for f in d["folds"]], [34, 34])
        self.assertEqual(d["folds"][0]["calibration"], ["b"])
        self.assertFalse(any(d["folds"][0]["values"][0]))
        self.assertEqual(d["folds"][1]["hits"], 0)
        t["routes"]["a"][1] = t["routes"]["b"][1]
        new = evaluate(t, BINDING, GRANT, control(), crossfit=True)
        for key in ("values", "addresses", "starts"):
            self.assertEqual(new["folds"][0][key], d["folds"][0][key])
        with self.assertRaises(ValueError):
            score_disjoint(t, {}, {}, GRANT, {}, ["a"], ["a"])

# Author · tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
