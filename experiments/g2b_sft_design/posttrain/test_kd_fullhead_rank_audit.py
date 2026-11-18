import copy
import math

from decimal import Decimal

import numpy as np
import pytest

import kd_fullhead_rank_audit as A
from kd_fullhead_rank_audit import AuditError, audit, sha

V, K = 6, 3
# row0: tied ranks at the K boundary (ids 2,3,4 tie) ; row1: logit gap -900 => float64 exp underflow
LOGITS = np.array([[2, 1, 0, 0, 0, -1], [5, 0, -895, -900, -900, -900]], dtype='<f4')
TOKENS = np.array([7, 8, 9, 2, 5, 1, 4], dtype='<i4')


def make(rows=None):
    lb, sb = LOGITS.tobytes(), TOKENS.tobytes()
    rb = rows or [dict(row_index=0, prefix_start=0, prefix_end=3, next_label_offset=3, next_label=2),
                  dict(row_index=1, prefix_start=1, prefix_end=4, next_label_offset=4, next_label=5)]
    for r in rb:
        r['prefix_sha256'] = sha(TOKENS[r['prefix_start']:r['prefix_end']].tobytes())
    m = dict(schema=A.SCHEMA, dtype=A.DTYPE, token_dtype=A.TOKEN_DTYPE, tie_policy=A.TIE_POLICY,
             filter=copy.deepcopy(A.IDENTITY_FILTER), rows=2, head_width=V, k=K,
             logits_sha256=sha(lb), source_sha256=sha(sb), rows_binding=rb, claims={})
    return lb, sb, m


def run(lb, sb, m, **kw):
    kw.setdefault('certify_digits', 50)
    return audit(lb, sb, m, pinned_head_width=V, pinned_logits_sha256=sha(lb),
                 pinned_source_sha256=sha(sb), **kw)


def test_tied_ranks_stable_and_masses_sum_to_one():
    r = run(*make())
    r0 = r['per_row'][0]
    assert r0['top_ids'] == [0, 1, 2] and r0['tied_at_boundary'] is True  # id 2 beats 3,4
    f = r0['float64_arithmetic']
    assert math.isclose(f['retained_mass'] + f['tail'], 1, abs_tol=1e-15)  # no renormalization
    iv = r0['certified_interval']
    for name in ('retained_mass', 'tail', 'tau'):
        # float64 may sit a few ulps outside the certified interval: that gap is why the labels differ
        assert float(iv[name]['lo']) - 4 * math.ulp(f[name]) <= f[name] <= float(iv[name]['hi']) + 4 * math.ulp(f[name])
        assert float(iv[name]['hi']) - float(iv[name]['lo']) < 1e-30
    assert r['historical_cache_certified'] is False


def test_underflow_float64_zero_but_interval_positive():
    r1 = run(*make())['per_row'][1]
    assert r1['float64_arithmetic']['underflowed_terms'] == 4
    # K-th (id 2) probability is ~e-391: float64 tau flushes to exactly 0, the interval keeps it positive
    assert r1['float64_arithmetic']['tau'] == 0.0
    tau = r1['certified_interval']['tau']
    assert Decimal(tau['lo']) > 0 and Decimal(tau['hi']) < Decimal('1e-380')


def test_refuses_certification_without_precision_or_wide_span():
    assert run(*make(), certify_digits=None)['certification'].startswith('refused')
    assert 'certified_interval' not in run(*make(), certify_digits=10)['per_row'][0]
    wide = LOGITS.copy(); wide[0, 5] = -2e5
    lb, sb, m = make(); lb = wide.tobytes(); m['logits_sha256'] = sha(lb)
    assert run(lb, sb, m)['certification'].startswith('refused')


def test_rejects_truncated_head_and_rows():
    lb, sb, m = make()
    with pytest.raises(AuditError, match='digest|truncated'):
        run(lb[:-4], sb, m)
    m2 = copy.deepcopy(m); m2['logits_sha256'] = sha(lb[:-4])
    with pytest.raises(AuditError, match='truncated'):
        audit(lb[:-4], sb, m2, pinned_head_width=V, pinned_logits_sha256=sha(lb[:-4]), pinned_source_sha256=sha(sb))
    m3 = copy.deepcopy(m); m3['head_width'] = V - 1
    with pytest.raises(AuditError, match='head width'):
        run(lb, sb, m3)
    m4 = copy.deepcopy(m); m4['rows_binding'] = m4['rows_binding'][:1]
    with pytest.raises(AuditError, match='row binding count'):
        run(lb, sb, m4)


def test_rejects_forged_hashes():
    lb, sb, m = make()
    m['logits_sha256'] = '0' * 64
    with pytest.raises(AuditError, match='logits digest'):
        run(lb, sb, m)
    lb, sb, m = make(); m['source_sha256'] = '1' * 64
    with pytest.raises(AuditError, match='source-byte digest'):
        run(lb, sb, m)
    lb, sb, m = make(); m['rows_binding'][0]['prefix_sha256'] = '2' * 64
    with pytest.raises(AuditError, match='prefix hash'):
        run(lb, sb, m)
    lb, sb, m = make()  # caller pin differs from the manifest/bytes
    with pytest.raises(AuditError, match='logits digest'):
        audit(lb, sb, m, pinned_head_width=V, pinned_logits_sha256='3' * 64, pinned_source_sha256=sha(sb))


def test_rejects_ambiguous_binding():
    rows = [dict(row_index=0, prefix_start=0, prefix_end=3, next_label_offset=3, next_label=2),
            dict(row_index=0, prefix_start=1, prefix_end=4, next_label_offset=4, next_label=5)]
    with pytest.raises(AuditError, match='ambiguous'):
        run(*make(rows))
    rows = [dict(row_index=0, prefix_start=0, prefix_end=3, next_label_offset=3, next_label=2),
            dict(row_index=1, prefix_start=0, prefix_end=3, next_label_offset=3, next_label=2)]
    with pytest.raises(AuditError, match='ambiguous'):
        run(*make(rows))


def test_rejects_wrong_next_label_offset_and_label():
    rows = [dict(row_index=0, prefix_start=0, prefix_end=3, next_label_offset=4, next_label=5),
            dict(row_index=1, prefix_start=1, prefix_end=4, next_label_offset=4, next_label=5)]
    with pytest.raises(AuditError, match='next_label_offset'):
        run(*make(rows))
    rows[0].update(next_label_offset=3, next_label=9)
    with pytest.raises(AuditError, match='next_label does not match'):
        run(*make(rows))


@pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf])
def test_rejects_non_finite_including_mask_values(bad):
    lb, sb, m = make()
    x = LOGITS.copy(); x[0, 4] = bad
    lb = x.tobytes(); m['logits_sha256'] = sha(lb)
    with pytest.raises(AuditError, match='non-finite'):
        run(lb, sb, m)


@pytest.mark.parametrize('key,val', [('top_p', .9), ('top_k', 2), ('min_p', .1), ('temperature', .7),
                                     ('masked_ids', [3]), ('logit_bias', [[1, 2.0]])])
def test_rejects_filter_masking(key, val):
    lb, sb, m = make(); m['filter'][key] = val
    with pytest.raises(AuditError, match='filtered'):
        run(lb, sb, m)


def test_rejects_format_and_tie_policy_not_represented():
    for key, val in (('dtype', 'float16_le'), ('tie_policy', 'unspecified')):
        lb, sb, m = make(); m[key] = val
        with pytest.raises(AuditError):
            run(lb, sb, m)


def test_claims_checked_against_recomputation():
    good = run(*make())['per_row'][0]
    lb, sb, m = make()
    f = good['float64_arithmetic']
    m['claims'] = {'0': dict(top_ids=good['top_ids'], retained_mass=f['retained_mass'], tail=f['tail'], tau=f['tau'])}
    run(lb, sb, m)
    for claim in (dict(top_ids=[0, 1, 3]), dict(top_ids=good['top_ids'], tail=f['tail'] * 1.01),
                  dict(top_ids=good['top_ids'], retained_mass=1.0), dict(top_ids=good['top_ids'], tau=f['tau'] * 2)):
        m['claims'] = {'0': claim}
        with pytest.raises(AuditError):
            run(lb, sb, m)
    m['claims'] = {'0': dict(top_ids=good['top_ids'], tail=f['tail'])}
    with pytest.raises(AuditError):  # float-only path (no certification) still rejects wrong claims
        m['claims']['0']['tail'] = 0.5
        run(lb, sb, m, certify_digits=None)


@pytest.mark.parametrize('digits', [30, 50, 90])
def test_serialized_intervals_enclose_exact_uniform_rationals(digits):
    from fractions import Fraction

    _, sb, m = make()
    lb = np.zeros((2, V), dtype='<f4').tobytes()
    m['logits_sha256'] = sha(lb)
    m['k'] = 2
    for r in run(lb, sb, m, certify_digits=digits)['per_row']:
        for metric, exact in [('retained_mass', Fraction(1, 3)),
                              ('tail', Fraction(2, 3)), ('tau', Fraction(1, 6))]:
            interval = r['certified_interval'][metric]
            assert Fraction(interval['lo']) < exact < Fraction(interval['hi'])


def test_nonuniform_intervals_against_high_precision_reference():
    from decimal import localcontext

    with localcontext() as ctx:
        ctx.prec = 160
        r = run(*make(), certify_digits=50)['per_row']
        for row, receipt in zip(LOGITS, r):
            vals = sorted((Decimal(float(x)) for x in row), reverse=True)
            e = [(x - vals[0]).exp() for x in vals]
            z = sum(e)
            for metric, exact in [('retained_mass', sum(e[:K]) / z),
                                  ('tail', sum(e[K:]) / z), ('tau', e[K-1] / z)]:
                bounds = receipt['certified_interval'][metric]
                assert Decimal(bounds['lo']) <= exact <= Decimal(bounds['hi'])
