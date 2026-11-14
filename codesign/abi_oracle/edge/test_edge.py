"""t-train.17.7: synthetic edge cases run through the real host C (edge_probe.c = attention(), store_kv(), g3_trained_route() from the
archived SFT-A build source) and the independent oracle; outcomes must agree bit for bit. Run (cwd codesign/abi_oracle): python3.11 -m unittest edge.test_edge"""
import os, subprocess, sys, tempfile, unittest
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent))
import oracle as o, fp32, body_attn as B, ffn_moe as M
F = np.float32
SRC = Path(os.environ.get('T64_DUMP_SRC', '/Volumes/NVM/Tensor64-Private/working/abi-oracle-dumps-20261113/src/e2e_decoder_v1'))
FLAGS = ['-O2', '-std=c11', '-fno-fast-math', '-ffp-contract=off', '-DE_F_CFG=704', '-DE_LOOPS_CFG=4', '-DX5V6_G=5', '-DX5V6_R=2',
         '-DX5V6_MOE_E=10', '-DX5V6_MOE_EXPERT=640', '-DX5V6_MOE_ROUTER_GEMV=0', '-DX5V6_A2=1', '-DX5V6_VOCAB=16384', '-DX5V6_CTX=256']
TMP = Path(tempfile.mkdtemp(prefix='edge', dir='/Volumes/NVM/AI_Agent_Runtime/tmp'))
EXE = TMP / 'edge_probe'

def setUpModule():
    subprocess.run(['cc', *FLAGS, '-w', f'-I{SRC}', str(HERE / 'edge_probe.c'), '-lm', '-o', str(EXE)], check=True)

def run(mode, payload):
    i, out = TMP / 'in.bin', TMP / 'out.bin'; i.write_bytes(payload)
    subprocess.run([str(EXE), mode, str(i), str(out)], check=True); return out.read_bytes()

def attn_c(ks, vs, q):
    n = len(ks); pl = np.uint32(n).tobytes() + b''.join(np.asarray(k, '<f4').tobytes() + np.asarray(v, '<f4').tobytes() for k, v in zip(ks, vs)) + np.asarray(q, '<f4').tobytes()
    b = run('attn', pl); rc = np.frombuffer(b[:4], '<u4')[0]; a = np.frombuffer(b[4:4 + 2048], '<f4')
    qc = np.frombuffer(b[2052:2052 + 1024], '<i2'); return rc, a, qc

def attn_o(ks, vs, q):
    kv = B.KV()
    for p, (k, v) in enumerate(zip(ks, vs)): kv.store(F(k), F(v), p)
    return B.attend(F(q), kv, len(ks) - 1)

def rand_kv(n, seed):
    r = np.random.default_rng(seed); return [r.normal(size=128).astype(F) for _ in range(n)], [r.normal(size=128).astype(F) for _ in range(n)]

def route_inputs(seed, tie=None):
    r = np.random.default_rng(seed); asset = r.normal(size=2 * 512 + 10 * 10 * 512).astype(F)
    W = asset[1024:].reshape(10, 10, 512)
    if tie: l, a, b = tie; W[l, b] = W[l, a]
    return asset, W

def route_c(asset, initial=1, src=None):
    src = np.zeros(512, F) if src is None else src
    b = run('route', np.uint32(initial).tobytes() + src.astype('<f4').tobytes() + asset.astype('<f4').tobytes())
    return int(np.frombuffer(b[:4], '<u4')[0]), np.frombuffer(b[4:14], np.uint8), np.frombuffer(b[20:60], '<f4')

def route_o(asset, initial=1, src=None):
    rt = (asset[:512], asset[512:1024], asset[1024:].reshape(10, 10, 512))
    try: ids, gate, _ = M.route(rt, src, bool(initial)); return 1, ids, gate
    except ValueError: return 0, None, None

class Edge(unittest.TestCase):
    def test_router_tie_agrees(self):
        # exact top-1 tie among the max: both refuse; tie below the max: both accept; no tie: ids+gates bit-equal
        for seed in range(6):
            for tie, want in ((None, 1), ((3, 1, 2), None), ((0, 4, 9), None)):
                asset, W = route_inputs(seed, tie)
                rc, ids, gate = route_c(asset); orc, oids, ogate = route_o(asset)
                self.assertEqual(rc, orc, (seed, tie))
                if rc: self.assertEqual(ids[:10].tolist(), oids.tolist()); self.assertEqual(gate.view(np.uint32).tolist(), ogate.view(np.uint32).tolist())
        # force a tie that IS the max: copy the argmax expert's row onto another expert in layer 5
        asset, W = route_inputs(11)
        oids = M.route((asset[:512], asset[512:1024], asset[1024:].reshape(10, 10, 512)), None, True)[0]
        top = int(oids[5]); W[5, (top + 1) % 10] = W[5, top]
        rc, _, _ = route_c(asset); orc, _, _ = route_o(asset); self.assertEqual((rc, orc), (0, 0))
        # same tie via the non-initial (previous-token hidden) path
        src = np.random.default_rng(5).normal(size=512).astype(F)
        asset, W = route_inputs(12); rt = (asset[:512], asset[512:1024], asset[1024:].reshape(10, 10, 512))
        top = int(M.route(rt, src, False)[0][2]); W[2, (top + 3) % 10] = W[2, top]
        self.assertEqual(route_c(asset, 0, src)[0], route_o(asset, 0, src)[0]); self.assertEqual(route_c(asset, 0, src)[0], 0)

    def test_q_quant_halfway_and_reciprocal(self):
        # max element 8191 -> qs == 1.0 exactly; others k+0.5 are exact RNE halfway cases (ties to even), incl. negatives and the clamp
        ks, vs = rand_kv(3, 1); q = np.zeros(512, F)
        for h in range(8):
            q[h * 64] = F(8191 if h % 2 == 0 else -8191)
            for d in range(1, 64): q[h * 64 + d] = F((d - 32) + 0.5 if h < 4 else -((d - 32) + 0.5))
        rc, a, qc = attn_c(ks, vs, q); self.assertEqual(rc, 1)
        exp = np.empty(512, np.int16)
        for h in range(8):
            mx = max(F(np.max(np.abs(q[h * 64:h * 64 + 64]))), F(1e-8)); qs = F(mx / F(8191))
            exp[h * 64:h * 64 + 64] = np.clip(o.rne(q[h * 64:h * 64 + 64] / qs), -8191, 8191)
        self.assertTrue((qc == exp).all()); self.assertTrue((a.view(np.uint32) == attn_o(ks, vs, q).view(np.uint32)).all())
        self.assertTrue(all(int(qc[d]) % 2 == 0 for d in range(1, 64)))   # k+0.5 -> nearest even
        # random magnitudes: C (divide) == oracle (divide); the reciprocal-multiply variant (attn_gqa.c kernel) must differ somewhere, else this test cannot tell them apart
        r = np.random.default_rng(9); diff = 0
        for t in range(40):
            q = (r.normal(size=512) * 10.0 ** r.integers(-3, 4)).astype(F); rc, a, qc = attn_c(ks, vs, q); self.assertEqual(rc, 1)
            self.assertTrue((a.view(np.uint32) == attn_o(ks, vs, q).view(np.uint32)).all(), t)
            for h in range(8):
                x = q[h * 64:h * 64 + 64]; qs = F(max(F(np.max(np.abs(x))), F(1e-8)) / F(8191))
                self.assertTrue((qc[h * 64:h * 64 + 64] == np.clip(o.rne(x / qs), -8191, 8191)).all())
                diff += int((np.clip(o.rne(x * F(F(1) / qs)), -8191, 8191) != np.clip(o.rne(x / qs), -8191, 8191)).sum())
        self.assertGreater(diff, 0)

    def test_softmax_weight_quant_and_kv_boundary(self):
        # n around the 128 half boundary and the 256 context end, flat scores (q=0 -> all weights equal before vs) and random scores
        ks, vs = rand_kv(256, 2); r = np.random.default_rng(4)
        for n in (1, 2, 127, 128, 129, 255, 256):
            for kind in ('rand', 'zero', 'tiny'):
                q = {'rand': r.normal(size=512), 'zero': np.zeros(512), 'tiny': r.normal(size=512) * 1e-30}[kind].astype(F)
                rc, a, _ = attn_c(ks[:n], vs[:n], q); self.assertEqual(rc, 1)
                self.assertTrue((a.view(np.uint32) == attn_o(ks[:n], vs[:n], q).view(np.uint32)).all(), (n, kind))
        # KV store: halfway k/v after int8 quant (max 127 -> scale 1.0; others j+0.5 -> RNE) at positions across both 128 halves
        k = np.zeros(128, F); v = np.zeros(128, F); k[0] = F(127); v[64] = F(-127)
        for d in range(1, 64): k[d] = F(d - 30 + 0.5); k[64 + d] = F(d - 30 + 0.5) if d > 1 else F(1)
        for d in range(64): v[d] = F(d - 30 + 0.5); v[64 + d] = F(-(d - 30 + 0.5)) if d else F(-127)
        ks2, vs2 = [k * F(1) for _ in range(256)], [v * F(1) for _ in range(256)]; q = r.normal(size=512).astype(F)
        for n in (128, 129, 256):
            rc, a, _ = attn_c(ks2[:n], vs2[:n], q); self.assertEqual(rc, 1)
            self.assertTrue((a.view(np.uint32) == attn_o(ks2[:n], vs2[:n], q).view(np.uint32)).all(), n)
        # position 256 is outside the context: C rejects (store_kv/attention is never reached by e_step: pos>=E_CTX -> -1); oracle KV has CTX=256
        self.assertEqual(B.CTX, 256)

if __name__ == '__main__': unittest.main()
