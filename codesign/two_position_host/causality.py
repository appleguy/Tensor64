#!/usr/bin/env python3
"""Necessary route-readiness gates, not a complete layer-major schedule."""
import argparse
import hashlib
import json
from pathlib import Path
import lease_model
import run

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / 'codesign/binding_chain_750/lever9/build-off-direct-archive/g5l2/source/benchmarks/n64/e2e_decoder_v1'
PINS = {
    ARCHIVE / 'e2e_core.c': '356680d05ca11b71482f0486b5a5d9fedfb84f8b1da5c02e9e911ee975111377',
    ARCHIVE / 'e2e_core.h': 'f24569e60fd98fb46f330bcc67e483fc2a91b268aaa9e3cd9f7f8bae89efafa6',
    ARCHIVE / 'host_engram_replay.c': '0e0f5138b16fcf892a3727f9164309457f5189eb708eca8dc2389d6bbabf2f7c',
    ARCHIVE / 'host_binding.h': 'e6ddb733b8f1776f2405c78429aaff97f8d1bab2fa9caa40ffeaab6967162382',
    ARCHIVE / 'g3_trained_router.h': '91ab939fd84b8575c3d6720f92c75ca8ae00a6ba98e1674a022f6b3a875cd7d8',
    ROOT / 'benchmarks/n64/g3_champ16k_runtime_v1/stage_trained_router.py': '170ba83eaddccf9f935c9f589248fe6c6df6c11be65cc044945054f844cf98bb',
    ROOT / 'codesign/two_position_host/verify.c': '0facb33f20fe7a906ddecdd68634e67edba8cf4a076799706b32a05b8fc282dc',
}


class Unavailable(ValueError):
    pass


class Gate:
    """Necessary symbolic gates; no kernels or complete schedule are executed.

    route0 and expert accounting refer to one selected comparison layer; the
    first-KV/shared markers refer to the source position's first layer. The
    first expert can be prefetched: these gates do not order its selection.
    No second target authorization is offered without executable proof.
    """
    def __init__(self, route0, draft, eos):
        if not 0 <= route0 < 10 or not 0 <= eos < 16384 or (draft is not None and not 0 <= draft < 16384):
            raise ValueError('invalid input')
        self.route0, self.draft, self.eos = route0, draft, eos
        self.route1 = self.winner = None
        self.first_loaded = self.kv_ready = self.shared_ready = self.second_loaded = False
        self.first_complete = self.resolved = self.stopped = False
        self.transfer_before_winner = False
        self.weight_bytes = 0
        self.second_transfer_bytes = 0

    def first_expert(self):
        if self.stopped or self.first_loaded: raise Unavailable('first expert unavailable')
        self.first_loaded = True
        self.weight_bytes += lease_model.EXPERT

    def first_kv(self):
        if self.stopped or not self.first_loaded or self.kv_ready: raise Unavailable('first KV producer unavailable')
        self.kv_ready = True

    def first_shared(self):
        if self.stopped or not self.kv_ready or self.shared_ready: raise Unavailable('first shared source unavailable')
        self.shared_ready = True

    def publish_route1(self, expert):
        if self.stopped or not self.shared_ready or self.route1 is not None: raise Unavailable('next route source unavailable')
        if not 0 <= expert < 10: raise ValueError('invalid expert')
        self.route1 = expert

    def second_expert(self):
        if self.route1 is None: raise Unavailable('second route not published')
        if self.draft is None or self.draft == self.eos: raise Unavailable('non-EOS draft unavailable')
        if self.stopped or self.second_loaded or (self.resolved and self.winner != self.draft):
            raise Unavailable('continuation stopped or rejected')
        self.second_loaded = True
        self.transfer_before_winner = not self.resolved
        if self.route1 != self.route0:
            self.second_transfer_bytes = lease_model.EXPERT
            self.weight_bytes += self.second_transfer_bytes

    def evaluate_second(self):
        if not self.kv_ready or not self.second_loaded or self.stopped:
            raise Unavailable('second candidate prerequisites unavailable')
        # This model has neither a resumable decoder nor proof that the first
        # candidate's layer-specific KV and the second candidate's preceding
        # layer states are ready. Never treat a route gate as that proof.
        raise Unavailable('candidate-layer prefix and causal KV not demonstrated')

    def complete_first(self):
        if not self.shared_ready or self.first_complete: raise Unavailable('first target incomplete')
        self.first_complete = True  # abstract fence; no claim that kernels were run

    def resolve_first(self, winner):
        if not self.first_complete or self.resolved: raise Unavailable('first target winner unavailable')
        if not 0 <= winner < 16384: raise ValueError('invalid winner')
        self.winner, self.resolved = winner, True
        self.stopped = winner == self.eos

    def authorize_second_target(self):
        if not self.resolved or self.stopped or self.winner != self.draft:
            raise Unavailable('first draft not accepted')
        raise Unavailable('second target computation not demonstrated')

    def report(self):
        return dict(model_expert_bytes=self.weight_bytes,
                    model_second_expert_transfer_bytes=self.second_transfer_bytes,
                    symbolic_transfer_before_first_winner=bool(self.second_transfer_bytes and self.transfer_before_winner),
                    discarded_second_transfer=bool(self.second_transfer_bytes and self.resolved and (self.stopped or self.winner != self.draft)),
                    stopped=self.stopped)

    def certify_full_schedule(self):
        raise Unavailable('partial route gates cannot certify executable layer-major scheduling')


def pin_sources():
    for path, expected in PINS.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError('source drift: ' + str(path))


def causal_cases(path):
    result = {}
    for line in Path(path).read_text().splitlines():
        if line.startswith('causal_case '):
            values = dict(part.split('=', 1) for part in line.split()[1:])
            name = values.pop('name')
            if name in result: raise ValueError('duplicate case')
            result[name] = values
    if not result: raise ValueError('no route-publication observations')
    return result


def replay_gate(case, selection, eos, layer=4):
    draft, winner = int(case['draft1']), int(case['winner0'])
    if (int(case['publish_after_selects']) != 1 or int(case['accepted1']) != int(draft == winner)
            or int(case['accepted1']) != selection['metadata']['accepted1']
            or int(case['evaluated_second']) != selection['metadata']['evaluated_second']):
        raise ValueError('unexpected observed route/order')
    lease_model.model_case(selection)  # validate both complete, stable-visit traces
    first_current = [int(x) for x in case['first_current'].split(',')]
    published = [int(x) for x in case['published'].split(',')]
    current = [int(x) for x in case['second_current'].split(',')]
    if len(first_current) != 10 or len(published) != 10 or current != published or int(case['evaluated_second']) != 1:
        raise ValueError('missing next-route evidence')
    if selection['traces'][1][0][0] != 0: raise ValueError('missing observed candidate')
    for l in range(10):
        if any(e != first_current[l] for p,e in selection['traces'][0] if p == l):
            raise ValueError('first route differs from captured first selection')
        if any(e != published[l] for p,e in selection['traces'][1] if p == l):
            raise ValueError('published route differs from captured second selection')
    route0 = next(e for p,e in selection['traces'][0] if p == layer)
    gate = Gate(route0, draft, eos)
    gate.first_expert()
    try:
        gate.second_expert()
    except Unavailable:
        pass
    else:
        raise AssertionError('unpublished route accepted')
    gate.first_kv(); gate.first_shared(); gate.publish_route1(published[layer]); gate.second_expert()
    try: gate.evaluate_second()
    except Unavailable: pass
    else: raise AssertionError('unsupported candidate-layer execution accepted')
    gate.complete_first(); gate.resolve_first(winner)
    try: gate.authorize_second_target()
    except Unavailable: pass
    else: raise AssertionError('unsupported second target authorized')
    return dict(layer=layer, route0=route0, published_route1=published[layer],
                draft=draft, target_winner=winner, accepted=draft==winner,
                observed_serial_candidate1_select_calls=len(selection['traces'][1]),
                observed_serial_candidate1_discarded=draft!=winner,
                **gate.report())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('route_log', type=Path)
    p.add_argument('publication_log', type=Path)
    args = p.parse_args()
    pin_sources()
    cases, selections = causal_cases(args.publication_log), lease_model.parse_log(args.route_log)
    eos = run.bound_eos()
    output = {name: replay_gate(cases[name], selections[name], eos) for name in ('accept_both', 'reject_first')}
    print(json.dumps({'scope': 'necessary symbolic gates only; full layer-major schedule unsupported',
                      'unpublished_second_route_rejected': True, 'cases': output}, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
