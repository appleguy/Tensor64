"""Dense assembly and the common C cursor. Run with -m from the workspace."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from . import haidass_joint_readout as dense
from .test_haidass_vocab_calendar import sample
from ..tick_e2e.joint_guest import array


def synthetic():
    receipt = sample()
    receipt["cuts"] = [dict(mode="old", cart=0, dest=dense.hvw.BASE + dense.hvw.BAND,
                            piece=0, bytes=512),
                       dict(mode="old", cart=512, dest=dense.hvw.BASE + dense.hvw.BAND + 512,
                            piece=1, bytes=dense.hvw.BAND-512),
                       dict(mode="old", cart=dense.hvw.BAND, dest=dense.hvw.BASE + 2*dense.hvw.BAND,
                            piece=2, bytes=dense.hvw.BAND)]
    return receipt


class DenseTest(unittest.TestCase):
    def test_dimensions(self):
        doc = dict(schema="tick-model-v1", layers=31, architecture="a", image="b",
                   top_k=0, experts=0)
        with self.assertRaises(ValueError):
            dense.md.check_model(doc)
        dense.md.check_model(dict(doc, routing="dense"))
        dense.md.check_model(dict(doc, experts=24, top_k=4))
        for e, k in ((1, 1), (0, 1), (1, 0), (False, False)):
            with self.assertRaises(ValueError):
                dense.md.check_model(dict(doc, routing="dense", experts=e, top_k=k))

    def test_cuts(self):
        wave, _ = dense.bind(synthetic())
        self.assertEqual(wave.known, ("weights",))
        self.assertEqual(wave.assembly.loads, (("cut0", "cut1"), ("cut2",)))
        for key in ("piece", "dest", "cart", "bytes"):
            bad = synthetic()
            bad["cuts"][1][key] += 8
            with self.assertRaises(ValueError):
                dense.bind(bad)


C = r"""
#include <assert.h>
struct state { unsigned mask, bytes, bands, live; };
static int step(void *ctx, const struct jg_action *a) {
    struct state *s=ctx;
    unsigned i=a->request;
    assert(i<3);
    if (a->opcode==JG_PI_ISSUE) {
        if (i==2) assert(s->bands==(EARLY ? 0u : 1u));
        for (unsigned j=0;j<3;j++) if (s->live & (1u<<j))
            assert(dst[j]+length[j]<=dst[i] || dst[i]+length[i]<=dst[j]);
        s->live |= 1u<<i;
        s->bytes += length[i];
    } else if (a->opcode==JG_PI_JOIN_RESTORE) {
        s->mask |= 1u<<i;
    } else if (a->opcode==JG_USE) {
        if (i<2) assert((s->mask&3)==3 && dst[0]+length[0]==dst[1]);
        if (i==1 || i==2) s->bands++;
    } else if (a->opcode==JG_RELEASE) {
        s->live &= ~(1u<<i);
    } else return JG_BAD;
    return JG_DONE;
}
int main(void) {
    struct jg_cursor cursor;
    struct jg_cart cart[3]={0};
    struct jg_ram ram[3];
    struct state s={0};
    for (unsigned i=0;i<3;i++) cart[i].catalog=true;
    jg_init(&cursor,3,cart,3,ram,3);
    assert(jg_run(&cursor,actions,sizeof(actions)/sizeof(*actions),step,&s)==JG_DONE);
    assert(s.mask==7 && s.bytes==132096 && s.bands==2 && !s.live);
}
"""


def check_receipt(receipt, cfg, parent):
    native = Path(__file__).resolve().parents[2]/"benchmarks/n64/tinybrain_staged_native"
    for penalty in (0, 2):
        config = dict(cfg, prices=dict(cfg["prices"], PI_SP_conflict=penalty))
        result = dense.solve(receipt, config)
        cols = result["precision"]
        row = cols["rows"][cols["index"]]
        assert row["early"] == (penalty == 0)
        assert result["traffic"]["pi_bytes"] == 132096 and not result["traffic"]["sd_calls"]
        assert row["metrics"].get("PI_SP_overlap", 0) <= receipt["clocks"]["o"]["w1"]
        code = '#include "joint_guest_consumer.h"\n' + array("actions",result["actions"])
        for name, index in (("dst", 1), ("length", 2)):
            values = ",".join(str(t[index]) for t in result["transfers"])
            code += f"static const unsigned {name}[]={{ {values} }};\n"
        with TemporaryDirectory(dir=parent) as folder:
            exe = str(Path(folder).resolve()/"cursor")
            subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror",
                            f"-DEARLY={int(row['early'])}", "-I"+str(native),
                            "-x", "c", "-", "-o", exe], input=code+C, text=True,
                           env={**os.environ,"TMPDIR":str(Path(folder).resolve())}, check=True)
            subprocess.run([exe], check=True)
        print("conflict price", penalty, "early", row["early"], "modeled ticks", row["wall"],
              "transfers", result["transfers"])


if __name__ == "__main__":
    if len(sys.argv) == 4:
        check_receipt(json.loads(Path(sys.argv[1]).read_text()),
                      json.loads(Path(sys.argv[2]).read_text()), sys.argv[3])
    unittest.main(argv=sys.argv[:1])


# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
