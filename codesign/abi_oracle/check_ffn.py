"""Bisect check t-train.17.4: per stage, feed the dumped input and compare with the dumped output bit for bit.
usage: python3 check_ffn.py --dump DIR --build G5L2_BUILD [--assets fsroot] [--pos-max 255]"""
import argparse, sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent / 'dump'))
import read_dump as R
import ffn_moe as M

ap = argparse.ArgumentParser(); ap.add_argument('--dump', type=Path, required=True); ap.add_argument('--build', type=Path, required=True)
ap.add_argument('--pos-max', type=int, default=255); ap.add_argument('--out', type=Path)
a = ap.parse_args()
blob = M.Blob(a.build / 'oracle/weights_full.bin'); ex = M.Experts(a.build / 'oracle/moe_experts.bin')
router = M.load_router(a.build / 'build/obj/fsroot/g3_router.bin')
bits = lambda v: np.asarray(v, np.float32).view(np.uint32)
eq = lambda x, y: bool(np.array_equal(bits(x), bits(y)))
by = {}
for k, p, g, r, l, arr in R.records(a.dump / 'run/trace.bin'):
    if k in (0, 1, 3, 4, 5, 8) and p <= a.pos_max: by.setdefault(p, {}).setdefault(k, []).append(((g, r, l), arr.copy()))
STG = ['shared', 'route_logits_gate', 'route_ids', 'route_vs_next_kind5', 'routed', 'mix']
cnt = {s: [0, 0] for s in STG}; bad = {}
def rec(s, ok, pos, key):
    cnt[s][0] += ok; cnt[s][1] += 1
    if not ok: bad.setdefault(s, []).append((pos, key))
prev = None
for p in sorted(by):
    d = by[p]
    pre = prev                                  # route set from pos-1 (kind 8, initial=0) or initial set at pos 0
    r8 = d.get(8, [])
    mine = {}
    for key, x in d[0]:
        g, r, l = key; layer = g * 2 + l
        kd = {k: dict(d[k])[key] for k in (3, 4, 5, 1)}
        sh, quant = M.shared_ffn(blob, layer, x)
        rec('shared', eq(sh, kd[3]), p, key)
        e, gb = int(kd[5][0]), kd[5].view(np.uint32)[1]
        gate = np.uint32(gb).view(np.float32)
        if pre is not None:
            rec('route_vs_next_kind5', pre[0][layer] == e and pre[1][layer] == gb, p, key)
        rt = M.routed_ffn(blob, ex, layer, e, quant)
        rec('routed', eq(rt, kd[4]), p, key)
        rec('mix', eq(M.mix(x, kd[3], kd[4], gate), kd[1]), p, key)
        if key == (0, 0, 0):                    # next-pos route from x + shared (dumped values)
            src = (x + kd[3]).astype(np.float32)
            if p == 0:
                init = [v for kk, v in r8 if kk[0] == 1] or None
            nxt = [(kk, v) for kk, v in r8 if kk[0] == 0]
            ids, gt, lg = M.route(router, src, False)
            okl = len(nxt) == 10 and all(eq(lg[i], nxt[i][1][:10]) and eq(gt[i:i + 1], nxt[i][1][10:11]) for i in range(10))
            oki = len(nxt) == 10 and all(int(ids[i]) == nxt[i][0][1] for i in range(10))
            rec('route_logits_gate', okl, p, key); rec('route_ids', oki, p, key)
            mine = (ids, gt.view(np.uint32))
    if p == 0:                                  # initial route (default_h) feeds pos 0's kind 5
        ids, gt, lg = M.route(router, None, True)
        ini = [v for kk, v in r8 if kk[0] == 1]
        rec('route_logits_gate', len(ini) == 10 and all(eq(lg[i], ini[i][:10]) and eq(gt[i:i + 1], ini[i][10:11]) for i in range(10)), p, 'init')
        for key, x in d[0]:
            layer = key[0] * 2 + key[2]; kv = dict(d[5])[key]
            rec('route_vs_next_kind5', int(ids[layer]) == int(kv[0]) and gt.view(np.uint32)[layer] == kv.view(np.uint32)[1], p, ('init',) + key)
    prev = mine
out = dict(positions=len(by), stages={s: f'{c[0]}/{c[1]}' for s, c in cnt.items()}, first_bad={s: v[:5] for s, v in bad.items()})
print(json.dumps(out, indent=1))
if a.out: a.out.write_text(json.dumps(out, indent=1) + '\n')
