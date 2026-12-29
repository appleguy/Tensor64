"""Run from the workspace with PYTHONPATH=repo python3 -B <this file>."""
from dataclasses import replace
from pathlib import Path
import subprocess
import tempfile
import unittest

from codesign.tick_e2e.event_ir import Event, Graph
from codesign.tick_e2e.graph_description import Call, Endpoint, GraphDescription, ValueRef, ValueSpec
from codesign.tick_e2e.verify_schedule import Interval
from codesign.tick_e2e.inventory import Quantity
from codesign.tick_e2e import joint_kv as kv
from codesign.tick_e2e import joint_kv_n1 as n1, joint_kv_v6 as v6

HERE = Path(__file__).resolve().parent
NATIVE = HERE.parents[1] / "benchmarks/n64/tinybrain"
LINKS = HERE.parents[2] / "lead/packed-lowering-20261228"
ARMS = ((128, 0), (64, 128))
BIG = 12 * 4 * 2 * 128 * 128

HARNESS = r"""
int main(void) {
    for (int j = 0; j < DIM/2; ++j) frequency[j] = powf(10000.0f, -2.0f*j/DIM);
    for (int pos = 0; pos < 18; ++pos) {
        position = pos;
        for (int layer = 0; layer < LAYERS; ++layer) {
            for (int i = 0; i < KV; ++i) {
                tile[0].attn.k[i] = ((i*11 + layer*7 + pos*3)%103 - 51) / 128.0f;
                tile[0].attn.v[i] = ((i*17 + layer*5 + pos*7)%89 - 44) / 32.0f;
            }
            for (int i = 0; i < D; ++i)
                tile[0].attn.q[i] = ((i*13 + layer*11 + pos*5)%97 - 48) / 64.0f;
            int query = layer != LAYERS - 1 || pos >= 13;
            append_attention(layer, 0, query);
            if (query && fwrite(tile[0].attn.attended, sizeof(float), D, stdout) != D) return 1;
        }
    }
#ifdef CHECK_KV_ADDRESS
    fprintf(stderr, "%td %td %td\n", (char *)TB_HISTORY_ROW(keys,0,0,0)-(char *)keys,
             (char *)TB_HISTORY_ROW(keys,0,1,0)-(char *)TB_HISTORY_ROW(keys,0,0,0),
             (char *)TB_HISTORY_ROW(values,0,0,0)-(char *)values);
    if (TB_KV_CAPACITY == 64) {
        int id = 0;
        initialized = 1;
        position = 64;
        if (forward(&id, 1, 0) != -1 || strcmp(error, "Context exhausted")) return 2;
    }
#endif
    return 0;
}
"""


def model_events():
    ids = ("start", "write", "read", "done")
    events = [Event(key, "history." + key, (ids[i-1],) if i else (), (), "fixture",
                    key if key in ("write", "read") else None) for i, key in enumerate(ids)]
    prices = {key: Quantity(1, "cp0_tick", "fixture", "one test tick")
              for key in ("write", "read")}
    return Graph(tuple(events), complete=True), prices, dict(zip(ids, (Interval(0, 0),
               Interval(0, 1), Interval(1, 2), Interval(2, 2))))


class TestHistory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sites = v6.sites()
        cls.maps = [next((LINKS / ("precision-v8-" + name) / "build").glob("*.nm")).read_text()
                    for name in ("control", "selected")]
        cls.layouts = tuple(v6.candidates(cls.maps[0], ARMS))

    def test_timed_versions(self):
        full = kv.choose(self.sites, self.layouts, budget=BIG, required=18)
        compact = kv.choose(self.sites, self.layouts, budget=BIG//2, required=18)
        graph, prices, witness = model_events()
        prior = kv.Version("sky", compact, (13,) * 12, self.sites)
        def bind(step, plan=compact, occupied=()):
            return kv.bind(self.sites, plan, graph, prices, witness, (step,),
                           epoch="sky", entry="start", boundary="done", prior=prior,
                           occupied=occupied)
        step = kv.Step("layer.11", 13, "write", "read")
        version, leases, reads = bind(step)
        assert version.next_positions[-1] == 14 and reads == (("layer.11", "read", 0, 14),)
        last = leases[-1]
        assert last.acquire == "write" and last.release == "done" and last.readers == ("read",)
        assert last.spans[0][0] == compact.bases[-8] + 13 * 128
        assert bind(replace(step, read=None))[2] == ()
        for bad in (replace(step, position=12), replace(step, read="start")):
            with self.assertRaises(ValueError):
                bind(bad)
        with self.assertRaisesRegex(ValueError, "relocated"):
            bind(step, full)
        with self.assertRaisesRegex(ValueError, "stale"):
            kv.bind(self.sites[::-1], compact, graph, prices, witness, (step,),
                    epoch="sky", entry="start", boundary="done", prior=prior)
        with self.assertRaisesRegex(ValueError, "unknown history"):
            bind(replace(step, read="absent"))
        with self.assertRaisesRegex(ValueError, "live history"):
            bind(step, occupied=(kv.Owner(last.spans[0], "start", "read"),))
        bind(step, occupied=(kv.Owner(last.spans[0], "start", "start"),))
        alias = replace(compact, bases=(compact.bases[0], *compact.bases[:-1]))
        for layout, occupied in ((alias, ()), (compact, (last.spans[0],))):
            with self.assertRaisesRegex(ValueError, "no legal"):
                kv.choose(self.sites, (layout,), budget=BIG, required=18, occupied=occupied)

    def test_n1_and_graph(self):
        sites, layout = n1.block_geometry(3, 128, 0, (0, 18 * 8 * n1.BLOCK))
        ref = ValueRef("attn")
        s = sites[2]
        d = GraphDescription("N1", "fixture", (Call("attn", "attention", "model",
            attributes={"kv_history": dict(site=s.name, lanes=s.lanes, row_bytes=s.row_bytes,
                    positions_per_row=16, stride_bytes=s.stride_bytes)}),),
            (ValueSpec(ref),), (), (Endpoint("out", ref),))
        assert kv.graph_sites(d) == (s,)
        graph, prices, witness = model_events()
        prior = kv.Version("n1", layout, (16,) * len(sites), sites)
        _, leases, _ = kv.bind(sites, layout, graph, prices, witness,
                (kv.Step(s.name, 16, "write", "read"),), epoch="n1", entry="start",
                boundary="done", prior=prior)
        assert leases[-1].spans == (((18 + 2)*n1.BLOCK, (18 + 3)*n1.BLOCK),)
        assert leases[0].spans == leases[1].spans

    def test_native(self):
        source = (NATIVE / "tinybrain.c").read_text()
        for layout in self.layouts:
            for nm in self.maps:
                v6.verify_link(layout, nm)
        all_results = []
        for scalar in (False, True):
            with tempfile.TemporaryDirectory(dir=HERE) as tmp:
                for i, budget in enumerate((None, BIG, BIG//2)):
                    prefix = "#define TB_V8 1\n" + ("#define TB_SCALAR_ATTENTION 1\n" if scalar else "")
                    code = source
                    if budget is not None:
                        layout = kv.choose(self.sites, self.layouts, budget=budget, required=18)
                        code = "#define CHECK_KV_ADDRESS 1\n" + v6.render(source, layout)
                    binary = Path(tmp) / "native"
                    command = ["cc", "-x", "c", "-std=c11", "-O2", "-ffp-contract=off", "-ffunction-sections",
                               "-fdata-sections", "-Wl,-dead_strip", "-I", str(NATIVE), "-o", str(binary), "-", "-lm"]
                    subprocess.run(command, input=prefix + code + HARNESS, text=True, check=True)
                    result = subprocess.run([binary], capture_output=True, check=True)
                    if i == 0:
                        expected = result.stdout
                        assert len(expected) == (18 * 12 - 13) * 768 * 4
                    else:
                        assert result.stdout == expected
                        assert result.stderr.strip() == (b"0 16384 0" if i == 1 else b"128 8192 128")
                        all_results.append(result.stderr.decode().strip())
        print("203 live outputs bitwise equal per kernel; key offset, head stride, value offset", all_results)


if __name__ == "__main__":
    unittest.main(verbosity=2)

# physical-memory · Codex GPT-6 · 01a2c2ee-ba17-7383-96e0-4ad9f27eedcf · trial-r79.1
