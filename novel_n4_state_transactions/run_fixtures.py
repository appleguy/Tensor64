#!/usr/bin/env python3
"""Runnable N4 HOST differential set. No private inputs, GPU, training or console."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import platform
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import torch

from decoder import (ATOL, RTOL, CANONICAL, CONTEXT, Engine, Graph, T64CSConfig,
                     sha_tensor, tensor_bytes)

HERE = Path(__file__).resolve().parent
ARCH = CANONICAL / 'experiments/teacher_transfer_v1/lightning16k_moe_engram_rank128_arch_draft_v1.json'
RESIDUALS = ['synthetic deterministic weights and IDs; no quality evidence',
             'HOST FP32 reference kernels, not deployed Q6/INT8 numerical ABI',
             'synthetic table dimensions; no trained checkpoint or corpus',
             'logical synchronous expert tags; no DMA/cache-coherence evidence',
             'no whole-model fit or N64 timing; no clean-data claim']


def configuration(profile):
    d = json.loads(ARCH.read_text())
    d.update(vocab_size=67, d_model=32, n_heads=4, n_kv_heads=2, head_dim=8,
             max_seq_len=512, shared_ffn_hidden=48, expert_ffn_hidden=40,
             head_rank=8)
    d['engram_v2'] = dict(orders=[2, 3], heads=4, d_head=4, rows=[127, 251],
                           seed=0, table_bits=4)
    if profile == 'unshared_per_step':
        d.update(n_groups=2, loops_per_group=[2, 1], kv_share_loops=False,
                 route_mode='per_step', top_k=2, moe_route_source='early_layer',
                 loop_inject=True, attn_headwise_gate=True)
    if profile == 'current':
        d.update(n_groups=1, loops_per_group=[2], kv_share_loops=False,
                 route_mode='per_step', moe_route_source='current')
    if profile == 'arch_width':
        d = json.loads(ARCH.read_text())
        # Full trunk, route and rank-head shapes, with explicit synthetic small tables.
        d['engram_v2']['rows'] = [127, 251]
    return T64CSConfig(**d)


def prompt(n, vocab):
    return [int((i * i * 17 + 29 * i + 11) % (vocab - 1)) for i in range(n)]


def state_equal(a, b, where):
    aa, bb = a.digests(), b.digests()
    if aa != bb:
        different = [k for k in aa.keys() | bb.keys() if aa.get(k) != bb.get(k)]
        raise AssertionError(dict(where=where, differing=different, actual=aa, expected=bb))


def next_outputs(graphs, states, refs):
    result = []
    for lane, (g, s, ref) in enumerate(zip(graphs, states, refs)):
        state_equal(s, ref, f'lane{lane}/before-next')
        if s.ended:
            for sample in (s, ref):
                try:
                    g.step(sample, 0)
                except RuntimeError as e:
                    assert str(e) == 'EOS requires document reset'
                else:
                    raise AssertionError('terminal feed accepted')
            result.append(dict(terminal=True, last_logits_sha256=sha_tensor(s.logits)))
            continue
        token = int(states[0].logits.argmax(-1).item())
        actual, expected = g.step(s, token), g.step(ref, token)
        state_equal(actual, expected, f'lane{lane}/next-serial')
        result.append(dict(probe_id=token, logits_sha256=sha_tensor(actual.logits),
                           state_sha256=actual.digests()['all']))
    return result


def gold(g, state, width):
    tokens = []
    work = state.clone()
    work.eos = None
    for _ in range(width):
        t = int(work.logits.argmax(-1).item())
        tokens.append(t)
        work = g.step(work, t)
    return tokens


@torch.no_grad()
def canonical_check(g, tokens, serial):
    """Independent canonical full-prefix execution; legitimate only before eviction."""
    assert len(tokens) <= CONTEXT
    m = g.model
    saved = m._route
    observed = {}

    def route(ridx, h, collect_stats=True):
        output = saved(ridx, h, collect_stats)
        observed[ridx] = (output[0].clone(), output[1].clone())
        return output

    m._route = route
    try:
        logits = m(torch.tensor([tokens], dtype=torch.int64))[0]
    finally:
        m._route = saved
    last = logits[:, -1:]
    assert torch.allclose(last, serial.logits, atol=ATOL, rtol=RTOL), float((last - serial.logits).abs().max())
    assert int(last.argmax(-1)) == int(serial.logits.argmax(-1))
    route_matches = 0
    base = 0
    for gi, loops in enumerate(g.cfg.group_loop_counts):
        for r in range(loops):
            for layer in range(g.cfg.n_physical_layers):
                step = base + r * g.cfg.n_physical_layers + layer
                ridx = step if g.cfg.route_mode == 'per_step' else gi * g.cfg.n_physical_layers + layer
                ix, ww = observed[ridx]
                assert torch.equal(ix[-1], serial.routes[step]), (ridx, step)
                assert torch.allclose(ww[-1], serial.gates[step], atol=ATOL, rtol=RTOL)
                route_matches += 1
        base += loops * g.cfg.n_physical_layers
    return dict(positions=len(tokens), max_logit_abs_error=float((last - serial.logits).abs().max()),
                exact_greedy=True, exact_route_steps=route_matches, atol=ATOL, rtol=RTOL)


class Suite:
    def __init__(self, profile, output):
        self.profile, self.output = profile, output
        cfg = configuration(profile)
        self.graphs = (Graph(cfg, 176), Graph(cfg, 177)) if profile != 'arch_width' else (Graph(cfg, 176),)
        if len(self.graphs) == 1:
            # Sharing immutable weights is allowed; decoder states remain independent.
            self.graphs = (self.graphs[0], self.graphs[0])
        self.engine = Engine(*self.graphs)
        self.cases, self.full_prefix, self.mutations = [], [], []
        self.comparisons = 0
        self.peak = dict(snapshot_bytes=0, delta_bytes=0, transaction_bytes=0,
                         logical_tensor_copies=0, logical_bytes_copied=0)

    def capture(self, lengths):
        saved = {}
        ids = prompt(max(lengths), self.graphs[0].cfg.vocab_size)
        for j, token in enumerate(ids, 1):
            self.engine.feed([token])
            if j in lengths:
                saved[j] = [s.clone() for s in self.engine.states]
                if j <= CONTEXT:
                    for lane, (g, s) in enumerate(zip(self.graphs, self.engine.states)):
                        check = canonical_check(g, ids[:j], s)
                        check.update(profile=self.profile, lane=lane)
                        self.full_prefix.append(check)
        return saved

    def candidate_check(self, tx):
        checks = []
        for lane, (g, base, deltas) in enumerate(zip(self.graphs, tx.base, tx.deltas)):
            ref = base.clone()
            for j, d in enumerate(deltas):
                ref = g.step(ref, d.token)
                staged = g.apply(base, deltas[:j + 1])
                state_equal(staged, ref, f'candidate/lane{lane}/position{j}')
                self.comparisons += 1
                checks.append(dict(lane=lane, position=j, state_sha256=ref.digests()['all'],
                                   logits_sha256=sha_tensor(d.logits)))
                if ref.ended:
                    break
        return checks

    def memory(self, meter):
        self.peak['snapshot_bytes'] = max(self.peak['snapshot_bytes'], meter.peak_snapshot_bytes)
        self.peak['delta_bytes'] = max(self.peak['delta_bytes'], meter.peak_delta_bytes)
        self.peak['transaction_bytes'] = max(self.peak['transaction_bytes'], meter.peak_transaction_bytes)
        self.peak['logical_tensor_copies'] = max(self.peak['logical_tensor_copies'], sum(meter.copies.values()))
        self.peak['logical_bytes_copied'] = max(self.peak['logical_bytes_copied'], sum(meter.bytes_copied.values()))

    def case(self, base, width, rejection, name=None, abort=False, eos=False):
        engine = self.engine
        engine.states = [s.clone() for s in base]
        ids = gold(self.graphs[0], base[0], width)
        if eos:
            # EOS at first accepted token, or at the zero-accept repair token.
            for s in engine.states:
                s.eos = ids[0]
        if rejection is not None:
            ids[rejection] = (ids[rejection] + 1) % self.graphs[0].cfg.vocab_size
        reference = [s.clone() for s in engine.states]
        before = [s.digests()['all'] for s in engine.states]
        tx = engine.begin(ids)
        comparisons = self.candidate_check(tx)
        k = tx.matching_prefix()
        assert k == (1 if eos and rejection is None else width if rejection is None else rejection)
        tx.accept_prefix(k)
        committed = ids[:k]
        if k < width and not tx.selected[0].ended:
            committed.append(tx.repair())
        if abort:
            tx.abort()
            assert [s.digests()['all'] for s in engine.states] == before
            committed = []
        else:
            tx.commit()
            for token in committed:
                reference = [g.step(s, token) for g, s in zip(self.graphs, reference)]
        self.memory(tx.meter)
        assert tx.closed and tx.ids == () and tx.base == [] and tx.deltas == [] and tx.selected is None
        probes = next_outputs(self.graphs, engine.states, reference)
        self.cases.append(dict(name=name or f'{self.profile}/p{base[0].pos}/M{width}/reject{rejection}',
            start_position=base[0].pos, M=width, rejected_at=rejection, accepted=k,
            committed=len(committed), abort=abort, eos=eos, status='PASS',
            end_position=engine.states[0].pos,
            target_state_sha256=engine.states[0].digests()['all'],
            draft_state_sha256=engine.states[1].digests()['all'],
            next_outputs=probes, candidate_comparisons=comparisons, memory=asdict(tx.meter)))
        return [s.clone() for s in engine.states]

    def mutation(self, name, base, ids, mutant, expected):
        da, db = mutant.digests(), expected.digests()
        diff = [k for k in da if k != 'all' and da[k] != db[k]]
        assert diff, f'falsifier failed to detect {name}'
        probe = int(expected.logits.argmax(-1).item())
        na, nb = self.graphs[0].step(mutant, probe), self.graphs[0].step(expected, probe)
        recipe = dict(profile=self.profile, fault=name, prefix_length=base.pos,
                      prefix_formula='(17*i*i + 29*i + 11) % (vocab_size-1)',
                      ids=ids, differing_components=diff,
                      bad_state_sha256=da['all'], correct_state_sha256=db['all'],
                      next_logits_match=sha_tensor(na.logits) == sha_tensor(nb.logits),
                      next_max_logit_abs_error=float((na.logits - nb.logits).abs().max()),
                      outcome='REJECT_MUTANT', claim_class='HOST_SYNTHETIC_UNCLEAN')
        self.mutations.append(recipe)
        return recipe

    def falsifiers(self, saved):
        g = self.graphs[0]
        for fault, length in [('early_forget', 7), ('engram_forget', 7),
                               ('rope_rebase', 256), ('group_alias', 256)]:
            base = saved[length][0]
            ids = [gold(g, base, 1)[0]]
            bad = g.apply(base, g.evaluate(base, ids, fault=fault))
            good = g.step(base, ids[0])
            self.mutation(fault, base, ids, bad, good)
        # Minimal overwritten-slot rollback: full ring, one rejected position, zero accept.
        base = saved[256][0]
        wrong = (int(base.logits.argmax(-1)) + 1) % g.cfg.vocab_size
        staged = g.step(base, wrong)
        broken = base.clone()
        broken.rings = staged.rings  # metadata-only rollback leaves the overwritten slot.
        repair = int(base.logits.argmax(-1))
        # At M=1, repair overwrites the same slot and can mask this bug. M=2 is needed.
        wrong2 = (wrong + 1) % g.cfg.vocab_size
        staged = g.apply(base, g.evaluate(base, [wrong, wrong2]))
        broken.rings = staged.rings
        bad, good = g.step(broken, repair), g.step(base, repair)
        self.mutation('metadata_only_rollback_M2_zero_accept', base, [wrong, wrong2], bad, good)
        # Cropped-prefix recomputation is deliberately a negative control, never an oracle.
        n = 257
        all_ids = prompt(n, g.cfg.vocab_size)
        cropped = g.initial()
        for token in all_ids[-CONTEXT:]:
            cropped = g.step(cropped, token)
        kept = saved[n][0]
        self.mutations.append(dict(fault='cropped_prefix_is_different_semantics', prefix_length=n,
            kept_absolute_position=kept.pos, cropped_rebased_position=cropped.pos,
            logits_match=sha_tensor(kept.logits) == sha_tensor(cropped.logits),
            max_logit_abs_error=float((kept.logits - cropped.logits).abs().max()),
            outcome='NOT_A_REFERENCE', claim_class='HOST_SYNTHETIC_UNCLEAN'))

    def protocol(self, base):
        e = self.engine
        e.states = [s.clone() for s in base]
        ids = gold(self.graphs[0], base[0], 2)
        tx = e.begin(ids)
        failures = []
        for label, fn in [('nested_begin', lambda: e.begin(ids)), ('reset_active', lambda: e.reset()),
                          ('feed_active', lambda: e.feed([1])), ('commit_unaccepted', tx.commit),
                          ('repair_unaccepted', tx.repair),
                          ('invalid_accept_prefix', lambda: tx.accept_prefix(0))]:
            try:
                fn()
            except (RuntimeError, ValueError):
                failures.append(label)
            else:
                raise AssertionError(label)
        tx.abort()
        try:
            tx.commit()
        except RuntimeError:
            failures.append('reuse_closed_transaction')
        else:
            raise AssertionError('closed transaction reused')
        e.reset()
        fresh = [g.initial(base[0].epoch + 1) for g in self.graphs]
        for actual, expected in zip(e.states, fresh):
            state_equal(actual, expected, 'document-reset')
        e.feed([9, 18])
        for token in (9, 18):
            fresh = [g.step(s, token) for g, s in zip(self.graphs, fresh)]
        probes = next_outputs(self.graphs, e.states, fresh)
        self.cases.append(dict(name=self.profile + '/document-reset-and-protocol', status='PASS',
                               guards=failures, next_outputs=probes,
                               target_state_sha256=e.states[0].digests()['all']))

    def run(self):
        lengths = [1, 7, 248, 255, 256, 257, 264, 520]
        if self.profile in ('unshared_per_step', 'current'):
            lengths = [7, 255, 256, 257, 264]
        if self.profile == 'arch_width':
            lengths = [7, 255, 256, 257]
        saved = self.capture(lengths)
        for n in lengths:
            for width in (1, 2, 4, 8):
                for rejection in [None] + list(range(width)):
                    self.case(saved[n], width, rejection)
                if self.profile == 'arch_a_graph':
                    for attempt in range(3):
                        self.case(saved[n], width, width // 2,
                                  name=f'abort-retry/p{n}/M{width}/attempt{attempt}', abort=True)
                    self.case(saved[n], width, None, name=f'EOS-accept/p{n}/M{width}', eos=True)
                    self.case(saved[n], width, 0, name=f'EOS-repair/p{n}/M{width}', eos=True)
        if self.profile == 'arch_a_graph':
            # A chained sequence crosses several evictions with independently advanced references.
            chain = saved[248]
            for i in range(24):
                width = (1, 2, 4, 8)[i % 4]
                chain = self.case(chain, width, None if i % 3 == 0 else (i % width), name=f'chain/{i}')
            self.falsifiers(saved)
        self.protocol(saved[max(lengths)])
        return dict(profile=self.profile, claim_class='HOST_SYNTHETIC_UNCLEAN', residuals=RESIDUALS,
                    config=asdict(self.graphs[0].cfg), cases=self.cases,
                    exact_candidate_state_comparisons=self.comparisons,
                    canonical_full_prefix_checks=self.full_prefix, falsifiers=self.mutations,
                    peak_payload_and_logical_copy_accounting=self.peak,
                    state_components=list(self.engine.states[0].tensors()) + ['metadata'])


def source_manifest():
    paths = [ARCH, CANONICAL / 'experiments/t64_quality/t64cs_hybrid.py',
             CANONICAL / 'experiments/t64_quality/moe_lookahead.py',
             CANONICAL / 'experiments/t64_quality/engram_v2.py',
             CANONICAL / 'experiments/t64_quality/model.py',
             CANONICAL / 'experiments/t64_quality/e2e_decoder_v1/sim_e2e_v1.py',
             CANONICAL / 'experiments/t64_quality/e2e_decoder_v1/blobfmt.py',
             CANONICAL / 'experiments/t64_quality/specdec_acceptance_v1.py',
             HERE.parent / 'proof/host_mtp_budget_proof.py',
             HERE.parent / 'strict_rdram_candidates.json', HERE / 'ABI.md',
             HERE / 'decoder.py', HERE / 'run_fixtures.py']
    n1 = HERE.parent / 'novel_n1_packed_abi/contract.json'
    if n1.exists():
        paths.append(n1)
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--profiles', nargs='+', default=['arch_a_graph', 'unshared_per_step', 'current'])
    ap.add_argument('--output', type=Path, default=HERE / 'results.json')
    args = ap.parse_args()
    assert args.output.resolve().is_relative_to(HERE), 'write only owned directory'
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    before = source_manifest()
    started = time.time()
    outputs = []
    for profile in args.profiles:
        print(json.dumps(dict(event='start', profile=profile)), flush=True)
        suite = Suite(profile, args.output)
        output = suite.run()
        outputs.append(output)
        print(json.dumps(dict(event='pass', profile=profile, cases=len(output['cases']),
                             candidate_comparisons=suite.comparisons, peak=suite.peak)), flush=True)
    after = source_manifest()
    assert before == after, 'source changed during run; repin and rerun'
    payload = dict(status='PASS', claim_class='HOST_SYNTHETIC_UNCLEAN', residuals=RESIDUALS,
        environment=dict(python=platform.python_version(), torch=torch.__version__,
                         platform=platform.platform(), threads=1, deterministic=True),
        host_elapsed_seconds=time.time() - started, sources_sha256=after, profiles=outputs)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
    print(json.dumps(dict(status='PASS', output=str(args.output), cases=sum(len(o['cases']) for o in outputs),
                         sha256=hashlib.sha256(args.output.read_bytes()).hexdigest())), flush=True)


if __name__ == '__main__':
    main()
