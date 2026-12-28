"""Independent checks of V6 per-row accounting, without checkpoints."""
from collections import Counter
from types import SimpleNamespace
import unittest

from . import v6_weight_layout as w


def row(name, dims, kind):
    weights, size = w.TYPES[kind]
    t = SimpleNamespace(name=name+".weight", shape=dims, tensor_type=SimpleNamespace(name=kind),
                        data_offset=224, n_bytes=w.math.prod(dims)*size//weights)
    return w.tensor_row(t)


def fixture(mode):
    model = {"token_embd": row("token_embd", (768, 32000), "Q6_K" if mode == "Q4" else mode),
             "output_norm": row("output_norm", (768,), "F32")}
    for i in range(12):
        for family in w.EXPERTS | w.ATTN | {"attn_norm", "ffn_norm", w.ROUTER}:
            name = f"blk.{i}.{family}"
            kind = mode
            if family in w.EXPERTS:
                dims = (512, 768, 24) if family == "ffn_down_exps" else (768, 512, 24)
            elif family in w.ATTN:
                dims = (768, 256 if family in {"attn_k", "attn_v"} else 768)
            else:
                dims = (768, 24) if family == w.ROUTER else (768,)
                kind = "F32"
            if kind == "Q4":
                kind = ("Q6_K" if family in {"attn_v", "ffn_down_exps"}
                        and i in (0, 3, 6, 9, 10, 11) else "Q4_K")
            model[name] = row(name, dims, kind)
    return model


class Layout(unittest.TestCase):
    def test_native(self):
        x = w.summarize(fixture("Q8_0"))
        self.assertEqual(x["stored"] + 767200, 408867040)
        self.assertEqual(x["pi8"], 106334592)
        self.assertEqual(x["active"], x["pi_projections"] + 961536)
        self.assertEqual(x["pi8"]-x["pi8_warm36"], 36*104448)

    def test_q4(self):
        q = fixture("Q4")
        types = Counter(t["type"] for t in q.values())
        self.assertEqual(types, {"Q4_K":72, "Q6_K":13, "F32":37})
        x = w.summarize(q)
        self.assertEqual(x["stored"] + 767200, 238510816)
        self.assertEqual(x["bundle_sectors"][:2], [1494, 1296])
        self.assertEqual(x["expert_packed_jobs"], [6]*12)
        self.assertEqual(sum(x["expert_separate_jobs"])*4, 312)
        self.assertEqual(x["head_sector_period"], 2)

    def test_quant_block_and_shapes(self):
        x = row("token_embd", (768,32000,1,1), "Q6_K")
        self.assertEqual(x["row_bytes"], 630)
        self.assertEqual(x["dimensions"], [768,32000])
        self.assertEqual(x["one_matrix_sectors"], 39376)
        with self.assertRaises(ValueError):
            row("token_embd", (752,32000), "Q4_K")

    def test_mixes(self):
        models = {"Q4_K_M": fixture("Q4"), "Q8_0": fixture("Q8_0"), "F16": fixture("F16")}
        q = w.summarize(models["Q4_K_M"])
        for name, delta, length in (("Table8", 5952000, 1), ("Table16", 28992000, 1),
                                    ("V8", 875520, 12), ("VO8", 4414464, 24),
                                    ("Gate8", 9437184, 12), ("Down8", 7004160, 12)):
            with self.subTest(name=name):
                row_ = w.make_mix(models, name)
                self.assertEqual(row_["active"]-q["active"], delta)
                self.assertEqual(len(row_["changed"]), length)

    def test_unchanged_q6_layers(self):
        models = {"Q4_K_M": fixture("Q4"), "Q6_K": fixture("Q6_K")}
        vo = w.make_mix(models, "VO6")
        self.assertEqual(len(vo["changed"]), 18)
        self.assertEqual(vo["head"], 20160000)
        self.assertEqual(vo["expert"], 34283520)
        self.assertEqual(vo["pi8"], 67498416)


if __name__ == "__main__":
    unittest.main()
