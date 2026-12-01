"""Focused HOST accounting verification; never runs models or kernels."""
from pathlib import Path
import csv
from fractions import Fraction
import hashlib
import json

HERE = Path(__file__).resolve().parent
j = json.loads((HERE/'cost_ledger.json').read_text())
checks = []


def check(name, value):
    assert value, name
    checks.append(name)


check('physical-minus-reserve-boundary', j['constants']['reserve_peak_limit_bytes'] == 7340032)
check('all-21-primary-rows', len(j['rows']) == 21)
check('all-84-placement-policy-rows', len(j['all_head_buffer_policy_rows']) == 84)
check('all-18-literal-block-sensitivities', len(j['literal_individual_block_sensitivity']) == 18)
check('CSV-row-count', len(list(csv.DictReader((HERE/'ledger.csv').open()))) == 21)
for path, record in j['input_manifest'].items():
    check('source-pinned:'+path, hashlib.sha256(Path(path).read_bytes()).hexdigest() == record['sha256'])
for e in (1,2):
    m = j['mamba_mixers'][str(e)]
    inner=512*e
    # Recompute projection shape without importing the implementation.
    params=512*(3*inner+128+inner//64)
    check('independent-projection-e'+str(e), params == m['linear_macs'])
    check('independent-state-e'+str(e), m['raw_state16_bytes'] == 2*inner*64+8*(inner+128))
for r in j['rows']:
    b=r['replaced_unique_blocks']; t=r['context']; e=r['expansion']
    check('state-composition:'+r['arm']+str(t),
          r['temporal_state_bytes'] == r['kv_bytes']+r['ssm_state_bytes'])
    check('complete-time-never-fabricated:'+r['arm']+str(t), r['complete_token_seconds'] is None)
    check('reserve-screen:'+r['arm']+str(t),r['optimistic_proxy_peak_bytes'] > 7340032)
    if b:
        # Even the architecture-altering optimistic one-history option, raw
        # state only and zero staging growth, does not reverse the rejection.
        raw=j['mamba_mixers'][str(e)]['raw_state16_bytes']
        one_history_proxy=7966616+2720*(t-256)+b*(raw-272*t)
        check('raw-one-history-zero-staging-still-over:'+r['arm']+str(t),one_history_proxy > 7340032)
    exact=Fraction(r['streamed_weight_bytes_per_token'],19460000)
    check('fast-PI-margin:'+r['arm']+str(t), abs(float(Fraction(4,5)-exact)-r['fast_pi_only_margin_seconds']) < 1e-12)
check('four-group-e1-PI-envelope-violation',j['rows'][9]['streamed_weight_bytes_per_token']-15568000 == 75792)
check('all-primary-matrix-proxies-over-budget',all(r['q6_matrix_proxy_seconds']>.8 for r in j['rows']))
check('one-group-no-prefetch-residual',j['rows'][3]['planned_proxy_peak_bytes']-(875136+j['rows'][3]['core_staging_growth_bytes']//3)-7340032 == 117368)
report=(HERE/'report.md').read_text()
check('rendered-tables-match-calculator', (HERE/'tables.md').read_text().strip() in report)
check('independent-review-absence-disclosed','No independent review' in report)
check('scan-source-premise-corrected','experimental row-of-64' in report)
check('no-report-placeholder','<!-- TABLES -->' not in report)
receipt=dict(label='HOST / UNCLEAN arithmetic verification only; no independent review',
             checks_passed=len(checks),checks=checks,
             not_verified=['inference','quality','physical fit','scan correctness/time','complete token time'])
(HERE/'verification.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps({k:v for k,v in receipt.items() if k!='checks'},indent=2))
