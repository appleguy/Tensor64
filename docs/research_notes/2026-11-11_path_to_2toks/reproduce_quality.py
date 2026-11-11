"""Read retained exactness receipts and calculate noise-planning arithmetic.

No model execution, training, console access, or private source copying.
"""
import hashlib
import json
import math
from pathlib import Path
from statistics import NormalDist

ROOT = Path('/Volumes/NVM/Tensor64-Private/working')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(receipt, expected):
    data = json.loads(receipt.read_text())
    pins_path = receipt.parent/'inputs.json'
    pins = json.loads(pins_path.read_text())
    assert data['physical'] and data['passed'] and not data['synthetic_untrained']
    assert not data['mismatches']
    assert sha(expected) == pins['expected_sha256']
    host = [line.split() for line in expected.read_text().splitlines() if line.strip()]
    guest = data['tokens']
    assert len(host)==len(guest)==128
    for i,(row,target) in enumerate(zip(guest,host)):
        assert int(row['index'])==int(target[0])==i
        assert int(row['input'])==int(target[1])
        assert int(row['id'])==int(target[2])
        assert row['crc'].lower()==target[3].lower()
    return {'receipt_path':str(receipt), 'expected_path':str(expected),
            'receipt_sha256':sha(receipt), 'expected_sha256':sha(expected),
            'inputs_sha256':sha(pins_path), 'rom_sha256':pins['rom_sha256'],
            'records_compared':len(guest), 'mismatches':0}


def main():
    paths = sorted(ROOT.glob('t64_gate_guest_fast_dev_*/run1/result.json'))
    assert len(paths)==15
    rows = [verify(path,path.parent.parent/'expected-t75.txt') for path in paths]
    rows.append(verify(ROOT/'t64_gate_guest_fast_profile_run1/result.json',
                       ROOT/'t64_gate_guest_dev_physical_v1/expected-t75-dev-g1-1140377.txt'))
    normal = NormalDist()
    zsum = normal.inv_cdf(0.95)+normal.inv_cdf(0.8)
    power=[]
    for rho in (0,0.5,0.9):
        sd=0.27*math.sqrt(2*(1-rho))
        power.append({'assumed_correlation':rho, 'paired_delta_sd':sd,
                      'paired_seeds_by_margin':{str(m):math.ceil((zsum*sd/m)**2) for m in (0.05,0.02,0.01)}})
    print(json.dumps({'schema':'path_2toks_quality_checks_v1',
        'physical_exactness':{'prompts':len(rows),'records':sum(r['records_compared'] for r in rows),
                             'scope':'retained physical vs integer-host oracle; not an absolute quality result','receipts':rows},
        'noise_planning':{'class':'ESTIMATED analytical planning, not observed statistical power',
                          'supplied_single_arm_sd':0.27,'one_sided_alpha':0.05,'power':0.8,'rows':power,
                          'limits':'Known-variance normal approximation; paired correlation unmeasured; tiny samples and repeated prompt bootstrap do not establish parity.'},
        'proposed_training_budget_tokens':{'three_pairs_50M_each':3*2*50000000,
                                           'three_pairs_200M_each':3*2*200000000}
    },indent=2,sort_keys=True))


if __name__=='__main__':
    main()
