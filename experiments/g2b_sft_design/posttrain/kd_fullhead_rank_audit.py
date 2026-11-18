"""Pure host audit of KD top-K rank evidence from raw full-head scorer logits.

Inputs are raw little-endian float32 logit bytes [rows, head_width] and the raw
int32 token-stream bytes that identify each row. Nothing is read from rounded
top-K caches. Does not run a model, touch a trainer, or change the KD gate.

Two arithmetic labels are reported and never mixed:
  float64_arithmetic: numpy/math float64; tiny exponentials may underflow to zero.
  certified_interval: Decimal at pinned precision, outward-widened bounds.
Certification is refused (not guessed) when precision/context is not pinned.
Tie policy: descending logit, ties broken by ascending token id.
"""
import hashlib
import json
import math
from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_EVEN

import numpy as np

SCHEMA = 'kd_fullhead_rank_audit/v1'
TIE_POLICY = 'logit_desc_then_id_asc'
DTYPE = 'float32_le'
TOKEN_DTYPE = 'int32_le'
IDENTITY_FILTER = dict(temperature=1.0, top_p=1.0, top_k=0, min_p=0.0,
                       masked_ids=[], logit_bias=[])
MIN_DIGITS = 30
MAX_SPAN = 1e5  # max logit span the Decimal exp context covers


class AuditError(ValueError):
    pass


def sha(b):
    return hashlib.sha256(bytes(b)).hexdigest()


def _need(cond, msg):
    if not cond:
        raise AuditError(msg)


def _int(v, name):
    _need(isinstance(v, int) and not isinstance(v, bool) and v >= 0, f'{name} must be a non-negative int')
    return v


def _bind_rows(rows, tokens, n_rows):
    _need(isinstance(rows, list) and len(rows) == n_rows, 'row binding count != logits rows')
    seen_idx, seen_span, out = set(), set(), []
    for r in rows:
        _need(isinstance(r, dict), 'row binding must be an object')
        i = _int(r.get('row_index'), 'row_index')
        s, e = _int(r.get('prefix_start'), 'prefix_start'), _int(r.get('prefix_end'), 'prefix_end')
        off, lab = _int(r.get('next_label_offset'), 'next_label_offset'), _int(r.get('next_label'), 'next_label')
        _need(i < n_rows and i not in seen_idx, 'ambiguous binding: duplicate or out-of-range row_index')
        _need((s, e) not in seen_span, 'ambiguous binding: two rows share one prefix span')
        seen_idx.add(i)
        seen_span.add((s, e))
        _need(s < e, 'empty row prefix')
        _need(off == e, 'next_label_offset must equal prefix_end (label is the token after the prefix)')
        _need(off < len(tokens), 'next label offset beyond source bytes')
        _need(int(tokens[off]) == lab, 'next_label does not match source token at offset')
        _need(r.get('prefix_sha256') == sha(tokens[s:e].tobytes()), 'row prefix hash mismatch')
        out.append((i, s, e, lab))
    return sorted(out)


def _rank_order(row):
    # stable and total: ascending id breaks logit ties
    return np.lexsort((np.arange(len(row)), -row.astype(np.float64)))


def _float_row(row, order, k):
    x = row.astype(np.float64)
    m = x[order[0]]
    e = np.exp(x - m)
    z = math.fsum(e)
    top, rest = e[order[:k]], e[order[k:]]
    return dict(retained_mass=math.fsum(top) / z, tail=math.fsum(rest) / z,
                tau=float(top[-1] / z),
                underflowed_terms=int(np.count_nonzero(e == 0)))


def _certified_row(row, order, k, digits):
    ctx = Context(prec=digits, Emin=-10**7, Emax=10**7, rounding=ROUND_HALF_EVEN)
    down = ctx.copy()
    up = ctx.copy()
    down.rounding = ROUND_FLOOR
    up.rounding = ROUND_CEILING
    # Decimal(float(binary32)) is exact. exp is correctly rounded to nearest
    # by Decimal, so its adjacent representables bound each exact exp endpoint.
    m = Decimal(float(row[order[0]]))
    lo = [Decimal(0), Decimal(0)]
    hi = [Decimal(0), Decimal(0)]
    for rank, i in enumerate(order):
        x = Decimal(float(row[i]))
        if x == m:
            l = h = Decimal(1)
        else:
            l = ctx.next_minus(ctx.exp(down.subtract(x, m)))
            h = ctx.next_plus(ctx.exp(up.subtract(x, m)))
        group = int(rank >= k)
        lo[group] = down.add(lo[group], l)
        hi[group] = up.add(hi[group], h)
        if rank == k - 1:
            tau_lo, tau_hi = l, h
    z_lo = down.add(*lo)
    z_hi = up.add(*hi)

    def interval(l, h):
        # str() preserves all digits; formatting with a fixed precision could
        # round both endpoints inward or collapse them to the same value.
        return dict(lo=str(down.divide(l, z_hi)),
                    hi=str(min(Decimal(1), up.divide(h, z_lo))))

    return dict(retained_mass=interval(lo[0], hi[0]), tail=interval(lo[1], hi[1]),
                tau=interval(tau_lo, tau_hi))


def audit(logit_bytes, source_bytes, manifest, *, pinned_head_width, pinned_logits_sha256,
          pinned_source_sha256, certify_digits=None):
    """Recompute and validate; raise AuditError on any inconsistency. Returns a receipt."""
    _need(isinstance(manifest, dict) and manifest.get('schema') == SCHEMA, 'bad manifest schema')
    _need(manifest.get('dtype') == DTYPE and manifest.get('token_dtype') == TOKEN_DTYPE,
          'numerical format not represented (need float32_le logits, int32_le tokens)')
    _need(manifest.get('tie_policy') == TIE_POLICY, 'tie policy not the pinned stable policy')
    _need(manifest.get('filter') == IDENTITY_FILTER,
          'filtered/masked/scaled scoring: not an unfiltered full-normalized head')
    n_rows, v, k = (_int(manifest.get(f), f) for f in ('rows', 'head_width', 'k'))
    _need(v == pinned_head_width, 'head width != pinned full-head width')
    _need(1 <= k <= v and n_rows >= 1, 'bad k/rows')
    _need(manifest.get('logits_sha256') == pinned_logits_sha256 == sha(logit_bytes),
          'logits digest mismatch (forged or unpinned)')
    _need(manifest.get('source_sha256') == pinned_source_sha256 == sha(source_bytes),
          'source-byte digest mismatch (forged or unpinned)')
    _need(len(logit_bytes) == n_rows * v * 4, 'truncated or oversized logits (rows*head_width*4 bytes)')
    _need(len(source_bytes) % 4 == 0, 'source bytes not whole int32 tokens')
    logits = np.frombuffer(logit_bytes, dtype='<f4').reshape(n_rows, v)
    _need(bool(np.isfinite(logits).all()), 'non-finite logit (nan/inf/-inf mask) in head')
    tokens = np.frombuffer(source_bytes, dtype='<i4')
    bound = _bind_rows(manifest.get('rows_binding'), tokens, n_rows)
    claims = manifest.get('claims') or {}

    cert_refusal = None
    if certify_digits is None:
        cert_refusal = 'no precision pinned'
    elif not isinstance(certify_digits, int) or certify_digits < MIN_DIGITS:
        cert_refusal = f'precision < {MIN_DIGITS} digits not represented'
    elif float(logits.max()) - float(logits.min()) > MAX_SPAN:
        cert_refusal = 'logit span exceeds the exp context'

    out_rows = []
    for i, s, e, lab in bound:
        row = logits[i]
        order = _rank_order(row)
        top_ids = [int(t) for t in order[:k]]
        f = _float_row(row, order, k)
        label_rank = int(np.flatnonzero(order == lab)[0]) if 0 <= lab < v else None
        _need(label_rank is not None, 'next label outside head')
        rec = dict(row_index=i, top_ids=top_ids, label_rank=label_rank,
                   tied_at_boundary=bool(k < v and row[order[k - 1]] == row[order[k]]),
                   float64_arithmetic=f)
        if cert_refusal is None:
            rec['certified_interval'] = _certified_row(row, order, k, certify_digits)
        out_rows.append(rec)
        c = claims.get(str(i))
        if c is not None:
            _check_claim(c, rec, f)
    return dict(schema=SCHEMA, rows=n_rows, head_width=v, k=k, tie_policy=TIE_POLICY,
                arithmetic_labels=dict(float64_arithmetic='not certified; rounding unbounded by this tool',
                                       certified_interval=('decimal precision %d, directed interval' % certify_digits
                                                           if cert_refusal is None else None)),
                certification='certified_interval' if cert_refusal is None else 'refused: ' + cert_refusal,
                historical_cache_certified=False, per_row=out_rows)


def _check_claim(c, rec, f):
    _need(c.get('top_ids') == rec['top_ids'], 'claimed top-K ids/order differ from recomputed (tie policy)')
    for name in ('retained_mass', 'tail', 'tau'):
        if name in c:
            iv = rec.get('certified_interval', {}).get(name)
            if iv is not None:
                # a float64 claim is one rounded double: allow 1 ulp around the interval
                v = float(c[name])
                ok = (math.isfinite(v) and 0 <= v <= 1
                      and Decimal(math.nextafter(v, -math.inf)) <= Decimal(iv['hi'])
                      and Decimal(iv['lo']) <= Decimal(math.nextafter(v, math.inf)))
            else:  # float-only: relative float64 slack, not a certificate
                ok = math.isclose(c[name], f[name], rel_tol=1e-9, abs_tol=0.0) or c[name] == f[name]
            _need(ok, f'claimed {name} not supported by recomputation')


def main(argv=None):
    import argparse
    from pathlib import Path
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('manifest'), ap.add_argument('logits'), ap.add_argument('source')
    ap.add_argument('--head-width', type=int, required=True)
    ap.add_argument('--logits-sha256', required=True)
    ap.add_argument('--source-sha256', required=True)
    ap.add_argument('--certify-digits', type=int)
    a = ap.parse_args(argv)
    r = audit(Path(a.logits).read_bytes(), Path(a.source).read_bytes(), json.loads(Path(a.manifest).read_text()),
              pinned_head_width=a.head_width, pinned_logits_sha256=a.logits_sha256,
              pinned_source_sha256=a.source_sha256, certify_digits=a.certify_digits)
    print(json.dumps(r, indent=1, sort_keys=True))


if __name__ == '__main__':
    main()
