#!/usr/bin/env python3
"""SCO-175. HOST oracle / ANALYTIC finite-buffer replay, never a device driver.

Only public synthetic token IDs and deterministic synthetic INT4 rows are used.
Run `python3 replay.py generate --out generated`; replay has no I/O outside files.
"""
from __future__ import annotations

import argparse
import ast
import bisect
import csv
import gzip
import hashlib
import io
import json
import math
import struct
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
_LIVE_CANONICAL = Path('/Volumes/NVM/AI_Coding_Projects/Tensor64')
CANONICAL = HERE / 'inputs' if (HERE / 'inputs').exists() else _LIVE_CANONICAL
ARCH = 'experiments/teacher_transfer_v1/lightning16k_moe_engram_rank128_arch_draft_v1.json'
ENGRAM = 'experiments/t64_quality/engram_v2.py'
ROW_BYTES, SECTOR_BYTES, PREFIX_LBA, COUNT_HZ = 34, 512, 8192, 46875000
RESIDUALS = [
    'UNCLEAN candidate configuration; no clean-data claim',
    'synthetic public token IDs and synthetic row values; no trained checkpoint',
    'candidate consumer time and allocation lifetime are unmeasured',
    'no new PHYS or EMU execution; no model-quality or full-RDRAM-fit result',
    'historic service domains do not calibrate candidate LBAs or a new card',
]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + '\n')


def next_prime(n):
    while n < 2 or any(n % d == 0 for d in range(2, math.isqrt(n) + 1)):
        n += 1
    return n


def splitmix(x):
    x = (x + 0x9E3779B97F4A7C15) & 0xffffffffffffffff
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xffffffffffffffff
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xffffffffffffffff
    return x ^ (x >> 31)


@lru_cache(None)
def multipliers(order, head, seed=0):
    base = splitmix((seed << 16) ^ (order << 8) ^ head)
    out = []
    for i in range(order + 1):
        base = splitmix(base + i)
        out.append((base & 0xffffffff) | 1)
    return tuple(out)


def row_hash(tokens, head, rows, seed=0):
    mult = multipliers(len(tokens), head, seed)
    h = 0
    for t, m in zip(tokens, mult):
        h ^= (t * m) & 0xffffffff
    h = (h ^ (h >> 15)) & 0xffffffff
    h = (h * mult[-1]) & 0xffffffff
    h ^= h >> 13
    return h % rows


class Config:
    def __init__(self, arch):
        self.arch = arch
        spec = arch['engram_v2']
        self.orders = spec['orders']
        self.heads = spec['heads']
        self.seed = spec.get('seed', 0)
        self.vocab = arch['vocab_size']
        assert self.orders == [2, 3] and self.heads == 4
        assert spec['table_bits'] == 4 and spec['d_head'] == 64
        self.rows = [next_prime(r) for r in spec['rows']]
        self.table_rows = [r for r in self.rows for _ in range(self.heads)]

    def indices(self, left, token):
        ctx = ([self.vocab] * 2 + list(left) + [token])[-3:]
        return [row_hash(ctx[-n:], k, self.rows[oi], self.seed)
                for oi, n in enumerate(self.orders) for k in range(self.heads)]


class Layout:
    def __init__(self, cfg, name):
        assert name in ('naive34', 'packed15')
        self.cfg, self.name = cfg, name
        self.base = []
        self.counts = []
        at = PREFIX_LBA
        for rows in cfg.table_rows:
            n = (rows * ROW_BYTES + 511) // 512 if name == 'naive34' else (rows + 14) // 15
            self.base.append(at)
            self.counts.append(n)
            at += n
        self.end = at

    def address(self, table, row):
        if not 0 <= table < 8 or not 0 <= row < self.cfg.table_rows[table]:
            raise ValueError('row outside table')
        if self.name == 'naive34':
            return self.base[table] + row * 34 // 512, row * 34 % 512
        return self.base[table] + row // 15, row % 15 * 34

    def spans(self, table, row):
        lba, off = self.address(table, row)
        first = min(34, 512 - off)
        ans = [(lba, off, first, 0)]
        if first < 34:
            ans.append((lba + 1, 0, 34 - first, first))
        return ans

    def sector(self, lba):
        table = bisect.bisect_right(self.base, lba) - 1
        if table < 0 or lba >= self.base[table] + self.counts[table]:
            raise ValueError('sector outside table payload')
        rel = lba - self.base[table]
        out = bytearray([0xA5] * 512)
        if self.name == 'packed15':
            first = rel * 15
            for row in range(first, min(first + 15, self.cfg.table_rows[table])):
                off = (row - first) * 34
                out[off:off + 34] = oracle_row(table, row)
        else:
            begin, end = rel * 512, (rel + 1) * 512
            for row in range(begin // 34, min((end + 33) // 34, self.cfg.table_rows[table])):
                rbegin = row * 34
                lo, hi = max(begin, rbegin), min(end, rbegin + 34)
                out[lo - begin:hi - begin] = oracle_row(table, row)[lo - rbegin:hi - rbegin]
        return bytes(out)


@lru_cache(300000)
def oracle_row(table, row):
    # Low nibble first, signed INT4, then a positive big-endian binary16 scale.
    packed = hashlib.sha256(b'T64-N3-public-row-v1\0' + struct.pack('>II', table, row)).digest()
    scale = struct.pack('>e', (1 + (table * 7 + row) % 31) / 128)
    return packed + scale


def decode_row(raw):
    vals = []
    for x in raw[:32]:
        for v in (x & 15, x >> 4):
            vals.append(v - 16 if v >= 8 else v)
    return vals, struct.unpack('>e', raw[32:])[0]


def fixtures(cfg, n=256):
    out = {'repeat': [7] * n, 'period8': [0, 1, 7, 42, 16383, 8192, 13, 101] * ((n + 7) // 8)}
    out['period8'] = out['period8'][:n]
    state, changing = 0x54364E33, []
    for _ in range(n):
        state = (state * 1664525 + 1013904223) & 0xffffffff
        changing.append((state >> 8) % cfg.vocab)
    out['changing'] = changing
    edge = []
    for pos in range(n):
        # Public bounded search: maximize naive crossings, then packed last slot.
        candidates = [(pos * 257 + j * 37) % cfg.vocab for j in range(128)]
        def score(tok):
            ids = cfg.indices(edge[-2:], tok)
            return (sum((r * 34 % 512) > 478 for r in ids),
                    sum(r % 15 == 14 for r in ids), -tok)
        edge.append(max(candidates, key=score))
    out['sector_edges'] = edge
    return out


def token_records(cfg, seqs, layout, slack=8, period=32, batch=1):
    for fi, (name, seq) in enumerate(seqs.items()):
        for pos, token in enumerate(seq):
            release = pos // batch * period
            rows = []
            for table, row in enumerate(cfg.indices(seq[max(0, pos - 2):pos], token)):
                lba, offset = layout.address(table, row)
                rows.append(dict(table=table, order=cfg.orders[table // cfg.heads], head=table % cfg.heads,
                                 row=row, lba=lba, offset=offset,
                                 spans=layout.spans(table, row), row_sha256=sha(oracle_row(table, row))))
            yield dict(fixture=name, fixture_id=fi, position=pos, token_id=token,
                       release=release, enqueue_earliest=release, consumer_deadline=release + slack,
                       time_unit='abstract_sector_service_unit', deadline_class='ANALYTIC assumption', rows=rows)


def sector_plan(record):
    plan = OrderedDict()
    for row in record['rows']:
        for lba, off, count, dst in row['spans']:
            plan.setdefault(lba, []).append((row['table'], off, count, dst))
    return plan


def contiguous_groups(lbas, max_sectors):
    groups = []
    for lba in sorted(lbas):
        if groups and lba == groups[-1][-1] + 1 and len(groups[-1]) < max_sectors:
            groups[-1].append(lba)
        else:
            groups.append([lba])
    return groups


class Cache:
    def __init__(self, capacity):
        self.capacity, self.data = capacity, OrderedDict()
        self.peak = 0

    def get(self, lba):
        if lba not in self.data:
            return None
        self.data.move_to_end(lba)
        return self.data[lba]

    def put(self, lba, data):
        if self.capacity == 0:
            return
        self.data[lba] = data
        self.data.move_to_end(lba)
        while len(self.data) > self.capacity:
            self.data.popitem(last=False)
        self.peak = max(self.peak, len(self.data))


def replay(records, layout, cache_sectors=8, row_slots=1, bram_sectors=1,
           warm=False, service=None, late=False, events=None, exposure_slack=0):
    """One controller; one SD command in flight; eager scatter into bounded row slots.

    Demand mode coalesces only adjacent missing sectors of ONE known token, up to
    BRAM/staging capacity. Physical replay deliberately uses only one-sector reads.
    No future token is addressed early. No independent SD/PI overlap multiplier.
    """
    if row_slots < 1 or not 1 <= bram_sectors <= 16 or cache_sectors < 0:
        raise ValueError('invalid finite capacity')
    records = list(records)
    cache = Cache(cache_sectors)
    warmup_misses = 0
    if warm:
        for rec in records:
            for lba in sector_plan(rec):
                if cache.get(lba) is None:
                    warmup_misses += 1
                    cache.put(lba, layout.sector(lba))
    slot_free = [0] * row_slots
    cursor = 0
    stats = dict(tokens=len(records), row_requests=len(records) * 8, sector_references=0,
                 unique_sector_requests=0, cache_hits=0, cache_misses=0, sd_commands=0,
                 sd_bytes=0, pi_copy_bytes=0, logical_row_bytes=len(records) * 272,
                 coalesced_sector_savings=0, duplicate_sector_savings=0, row_crossings=0,
                 wrong_rows=0, guard_failures=0, consumer_misses=0, late_total=0, late_max=0,
                 max_service_to_ready=0, max_exposed_per_token=0, exposed_total=0,
                 rejected_exposure_tokens=0, buffer_backpressure_tokens=0,
                 producer_backpressure_tokens=0, producer_wait_total=0,
                 bram_peak_sectors=0, row_slots_peak=0,
                 warmup_misses=warmup_misses, service_samples_consumed=0)
    token_summaries = []
    def event(kind, at, rec, **kw):
        if events is not None:
            events.append(dict(kind=kind, at=at, fixture=rec['fixture'], position=rec['position'], **kw))
    for rec in records:
        release, deadline = rec['release'], rec['consumer_deadline']
        event('token_known', release, rec, deadline=deadline)
        slot = min(range(row_slots), key=slot_free.__getitem__)
        start = max(cursor, release, slot_free[slot], deadline if late else release)
        if slot_free[slot] > max(cursor, release):
            stats['buffer_backpressure_tokens'] += 1
        stats['producer_backpressure_tokens'] += start > release
        stats['producer_wait_total'] += start - release
        stats['row_slots_peak'] = max(stats['row_slots_peak'], 1 + sum(t > start for t in slot_free))
        # A single current-token descriptor block, not an unbounded enqueue
        # queue. A trace offer waits at the external producer until admitted.
        event('enqueue', start, rec, offered_at=release, deadline=deadline)
        event('row_slot_acquire', start, rec, slot=slot)
        cursor = start
        rows_buf = bytearray([0xD3] * 16 + [0] * 272 + [0xD3] * 16)
        plan = sector_plan(rec)
        refs = sum(len(r['spans']) for r in rec['rows'])
        stats['sector_references'] += refs
        stats['unique_sector_requests'] += len(plan)
        stats['duplicate_sector_savings'] += refs - len(plan)
        stats['row_crossings'] += sum(len(r['spans']) > 1 for r in rec['rows'])
        missing = []
        def scatter(lba, data):
            guarded = b'\xC7' * 16 + data + b'\xC7' * 16
            assert len(guarded) == 544
            for table, off, count, dst in plan[lba]:
                lo = 16 + table * 34 + dst
                rows_buf[lo:lo + count] = guarded[16 + off:16 + off + count]
            assert guarded[:16] == guarded[-16:] == b'\xC7' * 16
        for lba in plan:
            data = cache.get(lba)
            if data is None:
                missing.append(lba)
                stats['cache_misses'] += 1
            else:
                stats['cache_hits'] += 1
                scatter(lba, data)
                event('cache_hit', cursor, rec, lba=lba)
        groups = contiguous_groups(missing, 1 if service else bram_sectors)
        stats['coalesced_sector_savings'] += len(missing) - len(groups)
        exposed = 0
        for group in groups:
            stats['bram_peak_sectors'] = max(stats['bram_peak_sectors'],len(group))
            index = stats['service_samples_consumed']
            if service is None:
                duration, exp, sample = len(group), len(group), None
            else:
                if index >= len(service['samples']):
                    raise ValueError('recorded service exhausted: no cycling or invented samples')
                sample = service['samples'][index]
                duration = sample['total_ticks']
                exp = duration - sample.get('dma_ticks', 0)
                stats['service_samples_consumed'] += 1
            event('sd_issue', cursor, rec, lbas=group, sectors=len(group),
                  bram_slots=list(range(len(group))), service_sample=index if service else None)
            if sample and 'dma_ticks' in sample:
                # C3 reserves a real measured short PI interval; all residual
                # issue/poll/copy cost remains exposed. No second controller.
                pi_start = cursor + sample['issue_all_ticks']
                event('pi_weight_begin', pi_start, rec, bytes=65536)
                event('pi_weight_end', pi_start + sample['dma_ticks'], rec, bytes=65536)
            cursor += duration
            exposed += exp
            stats['sd_commands'] += 1
            stats['sd_bytes'] += len(group) * 512
            stats['pi_copy_bytes'] += len(group) * 512
            for lba in group:
                data = layout.sector(lba)
                scatter(lba, data)
                cache.put(lba, data)
            event('sd_copy_complete', cursor, rec, lbas=group, bytes=len(group) * 512,
                  exposed_service=exp)
        if rows_buf[:16] != rows_buf[-16:] or rows_buf[:16] != b'\xD3' * 16:
            raise AssertionError('guard failure: reject layout')
        for row in rec['rows']:
            t = row['table']
            actual = bytes(rows_buf[16 + t * 34:16 + (t + 1) * 34])
            if actual != oracle_row(t, row['row']):
                raise AssertionError('wrong row: reject layout')
        ready = cursor
        consume = max(deadline, ready)
        lateness = max(0, ready - deadline)
        slot_free[slot] = consume
        stats['consumer_misses'] += lateness > 0
        stats['late_total'] += lateness
        stats['late_max'] = max(stats['late_max'], lateness)
        stats['max_service_to_ready'] = max(stats['max_service_to_ready'], ready - release)
        stats['max_exposed_per_token'] = max(stats['max_exposed_per_token'], exposed)
        stats['exposed_total'] += exposed
        stats['rejected_exposure_tokens'] += exposed > exposure_slack
        event('rows_ready', ready, rec, slot=slot)
        event('consumer', consume, rec, slot=slot, deadline=deadline, lateness=lateness)
        token_summaries.append(dict(position=rec['position'], ready=ready, deadline=deadline,
                                    lateness=lateness, exposed=exposed))
    stats.update(cache_capacity_sectors=cache_sectors, cache_peak_sectors=cache.peak,
                 row_slots=row_slots, row_staging_bytes=row_slots * 272, bram_capacity_sectors=bram_sectors,
                 rdram_payload_capacity_bytes=cache_sectors * 512 + row_slots * 272 + bram_sectors * 512,
                 descriptor_capacity=16, descriptor_peak=max((len(sector_plan(r)) for r in records), default=0),
                 controller_token_queue_capacity=1, sd_inflight_capacity=1,
                 ingress_policy='backpressure at producer; no queued future-token descriptors in runtime',
                 warm=warm, schedule='consumer_late_serial' if late else 'token_known_prefetch',
                 service_domain=service['domain'] if service else 'ANALYTIC sector demand; no seconds',
                 time_unit='CP0_Count_ticks' if service else 'abstract_sector_service_unit',
                 exposure_slack=exposure_slack,
                 fully_hidden_claim_rejected=bool(stats['consumer_misses'] or stats['rejected_exposure_tokens']),
                 evidence_class='HOST replay / ANALYTIC schedule', physical_candidate_claim=False)
    return stats, token_summaries


def parity(cfg, canonical):
    # Execute only the four scalar pure functions from canonical source, no torch,
    # model construction, dataset access, cache writes, GPU or checkpoint loading.
    tree = ast.parse((canonical / ENGRAM).read_text())
    names = {'is_prime', 'next_prime', '_splitmix', 'hash_multipliers'}
    tree.body = [ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)] + [
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    ns = {'_U32': 0xffffffff}
    exec(compile(ast.fix_missing_locations(tree), '<canonical scalar hash>', 'exec'), ns)
    assert cfg.rows == [ns['next_prime'](r) for r in cfg.arch['engram_v2']['rows']]
    for n in [2, 3]:
        for k in range(4):
            for seed in [0, 1, 1996]:
                assert multipliers(n, k, seed) == ns['hash_multipliers'](n, k, seed)
    # Independent canonical scalar exporter mixer, selected AST, not its INT8 layout.
    tree = ast.parse((canonical / 'experiments/t64_quality/export_engram_v2.py').read_text())
    keep = {'_splitmix', 'hash_multipliers', 'engram_v2_hash'}
    tree.body = [ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)] + [
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in keep]
    ns2 = {'_U32': 0xffffffff}
    exec(compile(ast.fix_missing_locations(tree), '<canonical export hash>', 'exec'), ns2)
    checked = 0
    for n in [2, 3]:
        for k in range(4):
            for i in range(1024):
                toks = [(i * 8191 + j * 4093) % (cfg.vocab + 1) for j in range(n)]
                assert row_hash(toks, k, cfg.rows[n - 2]) == ns2['engram_v2_hash'](n, k, toks, cfg.rows[n - 2])
                checked += 1
    return dict(canonical_export_hash_comparisons=checked, multipliers_and_prime_parity=True)


def validate_packing(cfg, seqs):
    result = {}
    for name in ['naive34', 'packed15']:
        layout = Layout(cfg, name)
        touched = set()
        for seq in seqs.values():
            for pos, token in enumerate(seq):
                touched.update(enumerate(cfg.indices(seq[max(0, pos - 2):pos], token)))
        for t, n in enumerate(cfg.table_rows):
            # 256 covers every residue in 34*r mod 512; includes all crossing
            # classes and exact end-at-512. Also last partial sectors/table edges.
            touched.update((t, r) for r in range(256))
            touched.update((t, r) for r in range(n - 32, n))
        crossing = 0
        for t, row in sorted(touched):
            actual = b''.join(layout.sector(lba)[off:off + count] for lba, off, count, _ in layout.spans(t, row))
            expected = oracle_row(t, row)
            assert actual == expected and decode_row(actual) == decode_row(expected)
            crossing += len(layout.spans(t, row)) > 1
        period_crossings = sum((r * 34 % 512) > 478 for r in range(256))
        total_crossings = sum((n // 256) * period_crossings + sum((r * 34 % 512) > 478 for r in range(n % 256))
                              for n in cfg.table_rows) if name == 'naive34' else 0
        result[name] = dict(validated_rows=len(touched), wrong_rows=0, crossing_tested_rows=crossing,
                            full_table_crossings=total_crossings, total_rows=sum(cfg.table_rows),
                            table_payload_bytes=sum(cfg.table_rows) * 34,
                            storage_bytes=(layout.end - PREFIX_LBA) * 512,
                            image_with_prefix_bytes=layout.end * 512, table_base_lbas=layout.base,
                            table_sector_counts=layout.counts, guard_padding_byte=0xA5)
    return result


def write_packet(out, cfg, records, layout):
    lbas = sorted({lba for r in records for lba in sector_plan(r)})
    # Sparse container, NEVER a directly flashable/device image.
    with (out / (layout.name + '.sectors')).open('wb') as f:
        f.write(struct.pack('>8sII', b'N3SECT01', 1, len(lbas)))
        for lba in lbas:
            f.write(struct.pack('>I', lba) + layout.sector(lba))
    with (out / (layout.name + '.packet')).open('wb') as f:
        f.write(struct.pack('>8s6I', b'N3PCKT01', 1, int(layout.name == 'packed15'), cfg.vocab,
                            len({r['fixture_id'] for r in records}), len(records), len(records) * 8))
        f.write(struct.pack('>16I', *cfg.table_rows, *layout.base))
        for rec in records:
            f.write(struct.pack('>5I', rec['fixture_id'], rec['position'], rec['token_id'],
                                rec['release'], rec['consumer_deadline']))
            for row in rec['rows']:
                f.write(struct.pack('>4I', row['table'], row['row'], row['lba'], row['offset']))
                f.write(oracle_row(row['table'], row['row']))
    return dict(sectors=len(lbas), sparse_container_bytes=16 + len(lbas) * 516)


def write_events(path, events):
    # Deterministic gzip (no timestamp/name); events sorted, stable at ties.
    with path.open('wb') as raw:
        with gzip.GzipFile(fileobj=raw, mode='wb', filename='', mtime=0) as gz:
            for ev in sorted(events, key=lambda e: e['at']):
                gz.write((json.dumps(ev, sort_keys=True, separators=(',', ':')) + '\n').encode())


def generate(args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    cfg = Config(json.loads((args.canonical / ARCH).read_text()))
    seqs = fixtures(cfg, args.tokens)
    dump(out / 'fixtures.json', dict(label='HOST public synthetic IDs / UNCLEAN wrapper', residuals=RESIDUALS,
                                   generator='replay.py fixtures; no corpus or tokenizer text', sequences=seqs))
    validation = dict(label='HOST', residuals=RESIDUALS, prime_rows=cfg.rows,
                      parity=parity(cfg, args.canonical), packing=validate_packing(cfg, seqs))
    demand_results = []
    for name in ['naive34', 'packed15']:
        layout = Layout(cfg, name)
        records = list(token_records(cfg, seqs, layout))
        with (out / (name + '.trace.jsonl')).open('w') as f:
            for rec in records:
                f.write(json.dumps(rec, sort_keys=True, separators=(',', ':')) + '\n')
        validation['packing'][name]['packet'] = write_packet(out, cfg, records, layout)
        for fixture, seq in seqs.items():
            for batch, row_slots in [(1, 1), (4, 1), (4, 4), (16, 1), (16, 4)]:
                recs = list(token_records(cfg, {fixture: seq}, layout, batch=batch))
                for cache in [0, 8, 64]:
                    for warm in [False, True]:
                        for bram in [1, 16]:
                            events = []
                            stat, _ = replay(recs, layout, cache, row_slots, bram, warm, events=events)
                            stat.update(layout=name, fixture=fixture, batch=batch, period=32, deadline_slack=8)
                            ident = f'{name}-{fixture}-m{batch}-r{row_slots}-c{cache}-b{bram}-w{int(warm)}'
                            stat['event_file'] = 'events/' + ident + '.jsonl.gz'
                            (out / 'events').mkdir(exist_ok=True)
                            write_events(out / stat['event_file'], events)
                            demand_results.append(stat)
    dump(out / 'validation.json', validation)
    dump(out / 'demand_results.json', demand_results)
    with (out / 'demand.csv').open('w', newline='') as f:
        fields = ['layout', 'fixture', 'batch', 'warm', 'cache_capacity_sectors', 'row_slots',
                  'bram_capacity_sectors', 'rdram_payload_capacity_bytes', 'row_crossings',
                  'cache_hits', 'cache_misses', 'sd_commands', 'sd_bytes', 'pi_copy_bytes',
                  'coalesced_sector_savings', 'consumer_misses', 'late_max', 'buffer_backpressure_tokens']
        wr = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore', lineterminator='\n'); wr.writeheader(); wr.writerows(demand_results)
    print(json.dumps(dict(label='HOST', packing=validation['packing'], replay_cases=len(demand_results)), indent=2))


def run_one(args):
    cfg=Config(json.loads((args.canonical / ARCH).read_text()))
    fixture_file=HERE/'generated/fixtures.json'
    seq=json.loads(fixture_file.read_text())['sequences'][args.fixture][:args.tokens]
    layout=Layout(cfg,args.layout)
    records=list(token_records(cfg,{args.fixture:seq},layout,args.slack,args.period,args.batch))
    events=[]
    stat,tokens=replay(records,layout,args.cache,args.row_slots,args.bram,args.warm,
                       late=args.late,events=events,exposure_slack=args.exposure_slack)
    stat.update(fixture_sha256=sha(fixture_file.read_bytes()),fixture=args.fixture,layout=args.layout,
                tokens_detail=tokens,deadline_slack=args.slack,period=args.period,batch=args.batch)
    args.out.mkdir(parents=True,exist_ok=True)
    dump(args.out/'summary.json',stat)
    write_events(args.out/'events.jsonl.gz',events)
    print(json.dumps(stat,indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='command', required=True)
    gen = sub.add_parser('generate')
    gen.add_argument('--canonical', type=Path, default=CANONICAL)
    gen.add_argument('--out', type=Path, default=HERE / 'generated')
    gen.add_argument('--tokens', type=int, default=256)
    gen.set_defaults(func=generate)
    run=sub.add_parser('run',help='recompute and replay one bounded public fixture; all times are abstract units')
    run.add_argument('--canonical',type=Path,default=CANONICAL)
    run.add_argument('--fixture',choices=['repeat','period8','changing','sector_edges'],default='changing')
    run.add_argument('--layout',choices=['naive34','packed15'],default='packed15')
    run.add_argument('--tokens',type=int,default=256)
    run.add_argument('--cache',type=int,default=8)
    run.add_argument('--row-slots',type=int,default=1)
    run.add_argument('--bram',type=int,default=1)
    run.add_argument('--warm',action='store_true')
    run.add_argument('--late',action='store_true',help='retain consumer-triggered serial fallback')
    run.add_argument('--slack',type=int,default=8)
    run.add_argument('--exposure-slack',type=int,default=0)
    run.add_argument('--period',type=int,default=32)
    run.add_argument('--batch',type=int,default=1)
    run.add_argument('--out',type=Path,default=HERE/'custom_replay')
    run.set_defaults(func=run_one)
    args = ap.parse_args(); args.func(args)


if __name__ == '__main__':
    main()
