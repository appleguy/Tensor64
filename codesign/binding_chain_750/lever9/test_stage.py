"""Exercise staged C mapping on every real G3 layer/expert record."""
from __future__ import annotations

import ctypes
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from codesign.binding_chain_750.lever9 import stage_schedule
from scripts import x5v6_moe

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
BASE = HERE / "build-off/g5l2"
if not (BASE / "source/benchmarks/n64/e2e_decoder_v1/main.c").is_file():
    BASE = ROOT / "codesign/binding_chain_750/lever6/build-off/g5l2"
SRC = BASE / "source/benchmarks/n64/e2e_decoder_v1"
PATCHES = {
    "x5v6_ring_sched.h": stage_schedule.patch_sched,
    "x5v6_chain.h": stage_schedule.patch_chain,
    "e2e_core.h": stage_schedule.patch_header,
    "e2e_core.c": stage_schedule.patch_core,
    "main.c": stage_schedule.patch_main,
}


def mapper(source: str, name: str) -> str:
    body = source.split("static bool map_stream_layer(", 1)[1]
    body = body.split("\n/* ---- streaming: load k", 1)[0]
    return f"static bool {name}(" + body


class StageTests(unittest.TestCase):
    def test_source_drift_fails_closed(self):
        for name, patch in PATCHES.items():
            original = (SRC / name).read_text()
            changed = patch(original)
            self.assertNotEqual(original, changed, name)
            self.assertEqual(original, (SRC / name).read_text(), name)
            with self.assertRaises(ValueError, msg=name):
                patch(changed)

    def test_real_record_mapping_executes_exact_staged_c(self):
        """Run the actual before/after C map functions; compare every operand."""
        original = (SRC / "main.c").read_text()
        changed = stage_schedule.patch_main(original)
        preamble = r"""
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#define E_D 512
#define E_F 704
#define E_NMAT 7
#define E_LAYERS 10
#define E_STEPS 20
#define LAYERS_PER_GROUP 2
#define LOOPS_PER_GROUP 2
#define X5V6_FFN_DATA_PAD 0
#define X5V6_MOE_E 10
#define X5V6_MOE_EXPERT 640
#define X5V6_A2 1
#define G3_QKV_BYTES 198144u
#define X5_STEP_FAIL(...) ((void)0)
typedef struct { unsigned rows, cols; const uint8_t *codes, *scales; } e_mat;
typedef struct {
    e_mat w[E_LAYERS][E_NMAT], moe_w[E_LAYERS][3];
    float attn_norm[E_LAYERS][E_D], ffn_norm[E_LAYERS][E_D];
    float step_embed[E_STEPS][E_D];
} e_model;
static struct { struct { unsigned expert_bytes[2]; } images[5]; } stream;
static size_t align64(size_t n) { return (n + 63u) & ~(size_t)63u; }
static float rdf32be(const uint8_t *p) {
    uint32_t n=(uint32_t)p[0]<<24 | (uint32_t)p[1]<<16 | (uint32_t)p[2]<<8 | p[3];
    float f; memcpy(&f,&n,sizeof f); return f;
}
static const unsigned MAT_ROWS[E_NMAT] = {512, 128, 128, 512, E_F, E_F, 512};
static const unsigned MAT_COLS[E_NMAT] = {512, 512, 512, 512, 512, 512, E_F};
"""
        footer = r"""
static bool same_mat(const e_mat *a, const e_mat *b) {
    if(a->rows!=b->rows || a->cols!=b->cols) return false;
    size_t codes=(size_t)a->rows*a->cols/2;
    size_t scales=(a->rows/8)*((a->cols+63)/64)*2;
    return !memcmp(a->codes,b->codes,codes) && !memcmp(a->scales,b->scales,scales);
}
int compare_mapping(const uint8_t *record, const uint8_t *front,
                    const uint8_t *tail, const uint8_t *expert) {
    e_model a={0},b={0};
    stream.images[0].expert_bytes[0]=495360u;
    if(!base_map(&a,0,0,record,883328u)) return 1;
    if(!split_map(&b,0,0,front,883328u,tail,expert)) return 2;
    for(unsigned k=0;k<E_NMAT;++k) if(!same_mat(&a.w[0][k],&b.w[0][k])) return 10+(int)k;
    for(unsigned k=0;k<3;++k) if(!same_mat(&a.moe_w[0][k],&b.moe_w[0][k])) return 20+(int)k;
    if(memcmp(a.attn_norm,b.attn_norm,sizeof a.attn_norm)) return 30;
    if(memcmp(a.ffn_norm,b.ffn_norm,sizeof a.ffn_norm)) return 31;
    if(memcmp(a.step_embed,b.step_embed,sizeof a.step_embed)) return 32;
    return 0;
}
"""
        work = HERE / "test-work"
        work.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="mapping-", dir=work) as tmp:
            c = Path(tmp) / "mapping.c"
            lib = Path(tmp) / "mapping.dylib"
            c.write_text(preamble + mapper(original, "base_map")
                         + mapper(changed, "split_map") + footer)
            compiler = shutil.which("clang")
            self.assertIsNotNone(compiler)
            subprocess.run([compiler, "-O2", "-std=c11", "-Wall", "-Wextra",
                            "-Werror", "-dynamiclib", str(c), "-o", str(lib)],
                           check=True, capture_output=True, text=True)
            native = ctypes.CDLL(str(lib))
            native.compare_mapping.argtypes = [ctypes.c_void_p] * 4
            native.compare_mapping.restype = ctypes.c_int
            checked = 0
            for group in range(5):
                blob = (BASE / f"build/obj/fsroot/x5v6_core_{group}.bin").read_bytes()
                for layer, rec in enumerate(x5v6_moe.validate_group(blob, 10, 640)):
                    shared = blob[rec["shared_off"]:rec["shared_off"]+rec["shared_bytes"]]
                    self.assertEqual(len(shared), 883328)
                    for expert_id in range(10):
                        off = rec["expert_off"] + expert_id * rec["expert_bytes"]
                        expert = blob[off:off+rec["expert_bytes"]]
                        arrays = [ctypes.create_string_buffer(b) for b in (
                            shared+expert, shared[:198144], shared[198144:], expert)]
                        self.assertEqual(native.compare_mapping(*arrays), 0,
                                         (group, layer, expert_id))
                        checked += 1
            self.assertEqual(checked, 100)

    def test_final_projection_fence_is_after_sync_and_before_attention(self):
        core = stage_schedule.patch_core((SRC / "e2e_core.c").read_text())
        callback = "if (r + 1 == m->loops_per_group[g] && be->qkv_retire)"
        q = core.index("if (!gemv_with_quant(s, be, &W[M_WQ]")
        retire = core.index(callback, q)
        rope = core.index("TICK(s, S_ROPE", q)
        attn = core.index("if (!attention(s, be, layer))", q)
        self.assertLess(q, retire)
        self.assertLess(retire, rope)
        self.assertLess(rope, attn)


if __name__ == "__main__":
    unittest.main()
