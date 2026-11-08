#!/usr/bin/env python3
"""Summarize successful matched synthetic physical trials without overstating stage clocks."""
import argparse
import json
import statistics
from pathlib import Path


def summary(values):
    return {'mean': statistics.fmean(values), 'min': min(values), 'max': max(values),
            'stdev_population': statistics.pstdev(values)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('trials', nargs='+', type=Path, help='trial directories containing result.json and inputs.json')
    args = p.parse_args()
    results = []
    runs = []
    identities = set()
    for path in args.trials:
        r = json.loads((path/'result.json').read_text())
        inputs = json.loads((path/'inputs.json').read_text())
        if not r.get('passed') or not r.get('physical') or not r.get('synthetic_untrained') or len(r['tokens']) != 128:
            raise ValueError(f'{path}: not a passed synthetic physical trial')
        identities.add((inputs['rom_sha256'], inputs['expected_sha256'], inputs['bank_sha256'], inputs['model_sha256']))
        all_tokens = []
        for i, row in enumerate(r['tokens']):
            if int(row['index']) != i: raise ValueError('missing or reordered tokens')
            tps = int(row['ticks_per_sec']); factor = 1000.0 / tps
            total, stage, eng, job, wait, other = [int(row[k]) for k in ('total_ticks','model_stage_ticks','engram_ticks','sd_job_ticks','sd_pi_wait_ticks','other_ticks')]
            if min(total,stage,eng,job,wait,other)<0 or stage+eng+job+wait+other != total:
                raise ValueError('overlapping or invalid timing buckets')
            all_tokens.append({'total_ms':total*factor,'model_stage_ms':stage*factor,
                               'engram_compute_ms':eng*factor,'instrumented_compute_ms':(stage+eng)*factor,
                               'sd_job_ms':job*factor,'sd_pi_wait_ms':wait*factor,'other_ms':other*factor})
        sampler=r.get('t75_sampler')
        if sampler is not None:
            factor=1000.0/sampler['ticks_per_sec']
            n=sampler['count']
            sampler={'mean_ms':sampler['total_ticks']*factor/n, 'min_ms':sampler['min_ticks']*factor,
                     'max_ms':sampler['max_ticks']*factor, 'count':n}
        results.extend(all_tokens)
        runs.append({'path':str(path),'total_ms':summary([t['total_ms'] for t in all_tokens]),'done':r['done'],'t75_sampler_in_other_ms':sampler})
    if len(identities)!=1: raise ValueError('cannot aggregate different ROM, CPU oracle, bank or model')
    rom, expected, bank, model = next(iter(identities))
    print(json.dumps({'synthetic_untrained':True,'physical':True,'trial_count':len(runs),
                      'generated_tokens':len(results),'rom_sha256':rom,'expected_sha256':expected,'bank_sha256':bank,'model_sha256':model,
                      'control_ms_per_token':478,
                      'timing_note':'Instrumented compute includes accelerator/PI waits; other includes uninstrumented compute, DMA stalls and scheduling. SD wait is job plus PI arbitration; CRC/logging excluded.',
                      'aggregate_ms':{k:summary([t[k] for t in results]) for k in results[0]}, 'trials':runs},indent=2))


if __name__ == '__main__': main()
