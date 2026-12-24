#!/usr/bin/env python3
"""check_export.py EXPORT.npz [--expect SCHEMA]   numpy only; reads the export, writes nothing.

Input-independent checks of what the console code (repo 9193ab935: n1.h, n1_rsp.h) assumes about weights.
Every W4 operand is at most 8191 in magnitude by construction, so each int32 row sum has a bound that
depends on the weights alone. A bound under 2^31 means no prompt can overflow it. Exit 1 on any FAIL."""
import argparse, hashlib, json, sys
import numpy as np

X, LUTMAX = 8191, 32640                       # operand limit; silu LUT peak (n1ref.LUT, Q9)
H = 32767                                     # hidden value before the mix weight: table x content clipped to 16 bits (n1_mf)
I32 = 2.0 ** 31
ap = argparse.ArgumentParser(); ap.add_argument('npz'); ap.add_argument('--expect'); a = ap.parse_args()
z = np.load(a.npz, allow_pickle=False); fails = []


def line(ok, name, text):
    print(f"{'ok  ' if ok else 'FAIL'} {name:34s} {text}")
    if not ok: fails.append(name)


# 1. schema: names, shapes, dtypes, model config, engram hash (all hard-coded in the console code)
meta = json.loads(str(z['meta'])); sig = []
shapes = {}
for k in sorted(z.files):
    if k in ('meta', 'engram.rows.weight'): continue
    v = z[k]; shapes[k] = (list(v.shape), str(v.dtype))
rows = sum(meta['engram_hash']['banks'])   # the table itself is checked against this further down
across = z['engram.filter'].shape[1] // 8
if 'site2_key.weight.codes' in z.files:     # a second read: rows hold its own values too, or not (the two need different programs)
    across = z['engram.rows.weight'].shape[1]
shapes['engram.rows.weight'] = f"f16 {rows}x{across}"
sig = hashlib.sha256(json.dumps([shapes, meta.get('config'), meta.get('engram_hash')], sort_keys=True).encode()).hexdigest()[:16]
line(a.expect in (None, sig), 'schema+config', f'{sig}' + ('' if a.expect else ' (no --expect given)'))

# 2. W4: codes are stored as nibble code+8; anything outside -8..7 bleeds into the neighbouring weight in the packer
w4 = [k[:-4] for k in z.files if k.endswith('.exp')]
lo, hi, smax, emax, A = 0, 0, 0, 0, {}
for n in w4:
    c, s, e = z[n + '.codes'], z[n + '.scales'].astype(np.int64), z[n + '.exp'].astype(np.int64)
    lo, hi = min(lo, int(c.min())), max(hi, int(c.max())); emax = max(emax, int(e.max()))
    s = s << (e.reshape(-1, 1, 1) if e.ndim else e); smax = max(smax, int(s.max()))
    stack = c if c.ndim == 3 else c[None]; s = s if s.ndim == 3 else s[None]
    E, R, C = stack.shape
    L1 = np.abs(stack.astype(np.int16)).reshape(E, R, C // 64, 64).sum(-1, dtype=np.int64)     # [E][rows][groups]
    S = np.repeat(s, 8, axis=2).transpose(0, 2, 1)                                              # [E][rows][groups]
    A[n] = (L1, S)
line(-8 <= lo and hi <= 7, 'W4 codes in -8..7', f'min {lo} max {hi}')
line(smax <= 65535, 'W4 scale<<exp fits u16', f'max {smax} (exp max {emax})')

# 3. int32 row sums: gate/up/content and every dense W4 matrix
cls = {}
halves = {L: [2 * int(e) + h for e in z[f'core.{L}.residual.experts'] for h in (0, 1)] for L in range(5) if f'core.{L}.residual.experts' in z.files}
row = lambda n: ((X * A[n][0] * A[n][1]) // 512 + 1).sum(-1)                                 # [E][rows]
for L, ix in halves.items():                                                                  # residual blocks add their tiles to the same gate and content sums
    for p in ('gate', 'up'):
        if f'core.{L}.residual.{p}' in A:
            cls[f'expert {p} + residual'] = max(cls.get(f'expert {p} + residual', 0), float((row(f'core.{L}.{p}')[ix] + row(f'core.{L}.residual.{p}')).max()))
for n, (L1, S) in A.items():
    if n.endswith('.down') and n.startswith('core.') and L1.shape[0] == 256: continue
    if '.residual.' in n: continue
    b = float(((X * L1 * S) // 512 + 1).sum(-1).max())
    key = ('expert ' + n.split('.')[-1]) if L1.shape[0] == 256 else n.split('.')[0]
    if n.endswith('up_shared'): key = 'up_shared'
    cls[key] = max(cls.get(key, 0), b)
for k, b in sorted(cls.items()):
    line(b < I32, f'int32 bound {k}', f'{b / I32:.3f} of 2^31')

# 4. expert down: one int32 sum over the K experts of a visit. h <= H*mq/32768 and, with s15's shared mix scale, sum(mq) <= full*32768,
#    full the largest power of two below K, so the worst row is H times the full largest experts' L1*scale/512 (routing- and input-independent)
K = json.loads(str(z['meta']))['config'].get('topk', 32) if 'meta' in z.files else 32
K *= z['core.0.gate.codes'].shape[0] // z['core.0.router.weight.codes'].shape[0]             # wide experts as pieces: each pick is that many
full = 1 << ((K - 1).bit_length() - 1)
for n, (L1, S) in A.items():
    if not (n.endswith('.down') and n.startswith('core.') and L1.shape[0] == 256): continue
    per, L, extra = (L1 * S).sum(-1) / 512.0, int(n.split('.')[1]), 0                          # [experts][rows]
    if f'core.{L}.residual.down' in A:
        extra = len(halves[L]); per[halves[L]] += (A[f'core.{L}.residual.down'][0] * A[f'core.{L}.residual.down'][1]).sum(-1) / 512.0
    per = np.sort(per, axis=0)                                                                 # [experts sorted][rows]
    b = H * per[-full:].sum(0) + per[-K:].sum(0) + K + extra
    s14 = (H + 1) * per[-1]                                                                    # s14: sum(mq) = 32768
    line(b.max() < I32, f'int32 bound {n} (mqk)', f'{b.max() / I32:.3f} of 2^31 (without mqk {s14.max() / I32:.3f})')

# 5. binary16 and float tables
for n in ['embedding.weight'] + [f'core.{i}.router.weight' for i in range(5)]:
    s = z[n + '.scales']; bad = int((((s >> 10) & 31) == 31).sum()); zero = int((s & 0x7fff == 0).sum()); neg = int((s >> 15).sum())
    line(not bad and not zero and not neg, f'W8 row scales {n}', f'inf/nan {bad}, zero {zero}, negative {neg}')
for n in ('attention_gain', 'ffn_gain', 'reread_gain', 'final_gain', 'route_offset', 'engram.filter', *(k for k in ('attention.q_norm', 'attention.k_norm') if k in z)):
    v = z[n]; line(bool(np.isfinite(v).all()), f'finite {n}', f'peak {np.abs(v).max():.3f}')
if 'attention.gate.codes' in z:
    c, s, b = (z[f'attention.gate.{k}'] for k in ('codes', 'scales', 'bias'))
    bad = int((((s >> 10) & 31) == 31).sum()) + int((s >> 15).sum()) + int((s & 0x7fff == 0).sum())
    line(c.shape == (8, 8, 512) and c.dtype == np.int8 and not bad and bool(np.isfinite(b).all()), 'attention gate', f'bad scales {bad}, bias peak {np.abs(b).max():.3f}')
# router query is int16 at 2^8 and saturates silently; an RMS-normalised vector is at most sqrt(512) times the gain
q = 256 * np.sqrt(512) * float(np.abs(z['attention_gain'][2:-1]).max())
line(True, 'router q worst case (info)', f'{q:.0f} of 32767' + (' CAN SATURATE (worst case only)' if q > 32767 else ''))
r = z['engram.rows.weight']; bad = 0; peak = 0.0
line(len(r) == rows, 'engram rows match the banks', f'{len(r)} rows, banks sum to {rows}')
for i in range(0, len(r), 1 << 20):
    c = r[i:i + (1 << 20)].view(np.uint16) & 0x7fff
    bad += int((c >= 0x7c00).sum()); peak = max(peak, float(np.where(c < 0x7c00, c, 0).max()))
p = float(np.frombuffer(np.uint16(int(peak)).tobytes(), np.float16)[0])
line(not bad, 'engram rows finite', f'inf/nan {bad}, peak {p:.3f}')
print(('FAIL: ' + ', '.join(fails)) if fails else 'PASS'); sys.exit(1 if fails else 0)
