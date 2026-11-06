#!/usr/bin/env python3
"""Extract numeric service records from existing PHYS evidence; replay on HOST.

No raw logs are copied, and no chronological sequence is fabricated from a
histogram. Recorded service samples are never cycled to enlarge sample counts.
"""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

from replay import (ARCH, CANONICAL, COUNT_HZ, HERE, RESIDUALS, Config, Layout,
                    dump, replay, sha, token_records, write_events)

OVERLAP = Path('/Volumes/NVM/Tensor64-Private/working/sd_pi_overlap_probe/captures/20261021T193526Z')
LONG = Path('/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_bram/captures/bram_20261021-170316')
TAIL = CANONICAL / 'benchmarks/n64/results/physical-sc64/sd-tail-2026-10-19_183429/run_01'


def summary(values):
    values = sorted(values)
    n = len(values)
    out = dict(n_recorded=n, min=min(values), max=max(values), unit='CP0_Count_ticks')
    for p in [0.50, 0.90, 0.95, 0.99, 0.999]:
        # At least ten recorded observations in the upper tail; still descriptive
        # within one session, never an independent multi-card population estimate.
        if n * (1 - p) >= 9.999:
            out[f'p{p * 100:g}'] = values[math.ceil(p * n) - 1]
    out['quantile_rule'] = 'nearest rank, >=10 upper-tail observations; one session only'
    return out


def parse_overlap(path):
    raw = (path / 'guest_usb.log').read_bytes()
    meta = json.loads((path / 'capture.json').read_text())
    assert meta['verdict'] == 'PASS'
    assert sha((path / 'sd_pi_overlap_probe.z64').read_bytes()) == meta['rom_sha256']
    cases = {}
    wanted = {'C0_BLOCK', 'C1_ASYNC_ALONE', 'C2_DMA_ALONE_64K', 'C3_OVERLAP_BRAM_64K'}
    for line in raw.decode(errors='strict').splitlines():
        if not line.startswith('T64BENCH,OVL_TRIAL,'):
            continue
        fields = dict(x.split('=', 1) for x in line.split(',')[2:])
        name = fields.pop('case')
        if name not in wanted:
            continue
        numeric = {k: int(v, 0) for k, v in fields.items()}
        assert numeric['integ'] == numeric['dom1'] == 1
        if name == 'C3_OVERLAP_BRAM_64K':
            assert numeric['crc_ok'] == numeric['sector_ok'] == 1
            assert numeric['total_ticks'] == sum(numeric[k] for k in
                ('issue_all_ticks', 'dma_ticks', 'first_poll_ticks', 'extra_spin_ticks', 'copy_ticks'))
        cases.setdefault(name, []).append(numeric)
    for name, samples in cases.items():
        assert len(samples) == 200 and [r['idx'] for r in samples] == list(range(200))
    assert set(cases) == wanted
    return dict(label='PHYS-source numeric extraction, not a new measurement',
                residuals=RESIDUALS, source_raw_path=str(path / 'guest_usb.log'), source_raw_sha256=sha(raw),
                capture_sha256=sha((path / 'capture.json').read_bytes()), rom_sha256=meta['rom_sha256'],
                source_domain='2026-10-21 SC64A9NQ69, one card/session, LBA 8192..524288, DOM1 5/5/15/1',
                count_hz_nominal=COUNT_HZ, samples=cases,
                summaries={k: summary([s['total_ticks'] for s in v]) for k, v in cases.items()},
                short_exposed_summary=summary([s['total_ticks'] - s['dma_ticks'] for s in cases['C3_OVERLAP_BRAM_64K']]))


def parse_long(path):
    raw = (path / 'trace/p5_sd8_bram_steady.csv').read_bytes()
    rows = list(csv.DictReader(raw.decode().splitlines()))
    pending, intervals = {}, []
    sd_outstanding = False
    unmatched_sd_ends, sd_begins, sd_ends = 0, 0, 0
    last_t = -1
    for row in rows:
        t, kind, ident = int(row['t_ticks']), row['type'], int(row['arg'])
        assert t >= last_t
        last_t = t
        if kind == 'SD_READ_BEG':
            assert not sd_outstanding
            sd_outstanding = True; sd_begins += 1
        elif kind == 'SD_READ_END':
            if not sd_outstanding:
                unmatched_sd_ends += 1
            sd_outstanding = False; sd_ends += 1
        elif kind == 'PI_ISSUE':
            assert ident not in pending
            pending[ident] = (t, sd_outstanding)
        elif kind == 'PI_COMPLETE':
            assert ident in pending
            begin, active = pending.pop(ident)
            intervals.append(dict(id=ident, begin_ticks=begin, end_ticks=t, ticks=t - begin,
                                  sd_outstanding_at_issue=active))
    assert not pending
    active = [s['ticks'] for s in intervals if s['sd_outstanding_at_issue']]
    idle = [s['ticks'] for s in intervals if not s['sd_outstanding_at_issue']]
    return dict(label='PHYS-source interval reconstruction; original strict verifier failed trace count',
                source_path=str(path / 'trace/p5_sd8_bram_steady.csv'), source_sha256=sha(raw),
                domain='2026-10-21 CDB3 full ~8.27 MB layer loads; never a 512B SD service curve',
                original_trace_edge_defect='one leading SD end/copy belongs to request before trace window',
                unmatched_sd_ends=unmatched_sd_ends, sd_begins=sd_begins, sd_ends=sd_ends,
                intervals=intervals, outstanding_summary=summary(active), idle_summary=summary(idle),
                reusable_for_short_read_timing=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=HERE / 'generated')
    ap.add_argument('--extract', action='store_true', help='read original private evidence; otherwise use saved numeric extraction')
    args = ap.parse_args(); out = args.out
    if args.extract:
        service = parse_overlap(OVERLAP)
        dump(out / 'service_samples.json', service)
        dump(out / 'long_domain_intervals.json', parse_long(LONG))
        raw = (TAIL / 'capture.json').read_bytes()
        data = json.loads(raw)
        assert data['run_status'] == 'complete_pass'
        dump(out / 'tail_domain_metadata.json', dict(label='PHYS-source summary, no chronological service replay',
             source_path=str(TAIL / 'capture.json'), source_sha256=sha(raw), rom_sha256=data['rom_sha256'],
             reason='histograms/top samples do not preserve per-request order; no fabricated ordered trace',
             summaries=data['telemetry']['summaries'], cases=data['telemetry']['cases']))
    else:
        service = json.loads((out / 'service_samples.json').read_text())
    cfg = Config(json.loads((CANONICAL / ARCH).read_text()))
    seqs = json.loads((out / 'fixtures.json').read_text())['sequences']
    results = []
    for name in ['naive34', 'packed15']:
        layout = Layout(cfg, name)
        for fixture, seq in seqs.items():
            # <=16 token subset, no wrapping the 200 recorded service observations.
            for case in ['C0_BLOCK', 'C3_OVERLAP_BRAM_64K']:
                for cache in [0, 64]:
                    for warm in [False, True]:
                        for slack_ms in [8, 40]:
                            recs = list(token_records(cfg, {fixture: seq[:16]}, layout,
                                         slack=slack_ms * COUNT_HZ // 1000, period=COUNT_HZ))
                            for rec in recs:
                                rec['time_unit'] = 'CP0_Count_ticks'
                            events = []
                            stat, tokens = replay(recs, layout, cache, 1, 1, warm,
                                service=dict(domain=case + '; ' + service['source_domain'], samples=service['samples'][case]),
                                events=events, exposure_slack=COUNT_HZ // 1000)
                            stat.update(layout=name, fixture=fixture, recorded_case=case,
                                        assumed_deadline_slack_ms=slack_ms, assumed_token_period_ms=1000,
                                        exposure_budget_ms=1, tokens=16, token_results=tokens,
                                        recorded_samples_available=200, cycles=0, sample_reuse_across_scenarios=True,
                                        sample_population_note='same original session, not independent scenario measurements',
                                        source_raw_sha256=service['source_raw_sha256'],
                                        assumption='Recorded ordered services transferred to synthetic addresses. Not candidate latency.')
                            ident = f'phys-source-{name}-{fixture}-{case}-c{cache}-w{int(warm)}-d{slack_ms}'
                            stat['event_file'] = 'events/' + ident + '.jsonl.gz'
                            write_events(out / stat['event_file'], events)
                            results.append(stat)
    dump(out / 'service_replay_results.json', results)
    print(json.dumps(dict(label='HOST replay of PHYS-source samples / ANALYTIC deadlines', cases=len(results),
                          record_counts={k: len(v) for k, v in service['samples'].items()},
                          source_raw_sha256=service['source_raw_sha256']), indent=2))


if __name__ == '__main__':
    main()
