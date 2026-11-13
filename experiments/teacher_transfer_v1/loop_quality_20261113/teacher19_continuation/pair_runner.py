#!/usr/bin/env python3
"""Finite sequential teacher19 control flow. Default CLI never executes work.

The external admission/remote-owner adapter is intentionally not fabricated:
--execute fails closed until the real lead-lite lease and W680 process ownership
interfaces are connected. run_pair is exercised with CPU-only subprocesses.
"""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path

from owned_process import Cancelled, run_owned
from destination_commands import paired_commands
from check_outputs import check as check_output_identity
from event_outbox import Outbox
from output_mirror import snapshot

ARMS = ('sqqwen', 'sqnemo')
STAGES = ('export', 't75', 'greedy', 'loop400')


def component_plans(cache, attempts, python, attempt):
    pair = paired_commands(cache, attempts, python, attempt)
    result = []
    for arm, plan in zip(ARMS, pair['arms_in_order']):
        plan = dict(plan, arm=arm, cwd=str(Path(cache) / 'original/t'))
        result.append(plan)
    return result


def component_output_check(cache, arm, plan):
    source = Path(cache) / 'original/t'
    return check_output_identity(Path(plan['output']), arm,
                                 panel_source=source / 'sft_panel_x.py',
                                 loop_questions=source / 'loop_eval_questions.jsonl')


def component_mirror(arm_root, canonical_attempt_root, arm, deadline):
    """Snapshot an arm after caller authenticates the canonical NVM mount."""
    if arm not in ARMS:
        raise ValueError('invalid arm')
    return snapshot(arm_root, canonical_attempt_root, arm, deadline)


def run_pair(adapter, attempt, deadline):
    """Run a single sequential pair; adapter guards and outbox must fail closed.

    Adapter functions are the trust boundary: a lock or a prior TEST is not an
    allocation; an unverifiable interface must reject. Durable event queueing
    precedes sending. Success requires producer validation and mirror checks.
    """
    if deadline <= time.monotonic():
        raise TimeoutError('expired before admission')
    for guard in (adapter.admission, adapter.original_receipts, adapter.runtime,
                  adapter.canonical_inputs, adapter.cache_inputs, adapter.vacancy):
        guard(deadline)
    plans = adapter.plans(attempt)
    if tuple(p['arm'] for p in plans) != ARMS:
        raise ValueError('invalid pair order')
    for p in plans:
        if tuple(s['name'] for s in p['commands']) != STAGES:
            raise ValueError('invalid stage order')
    owner = adapter.reserve(attempt, deadline)
    finished = set()
    outbox = None
    try:
        outbox = Outbox(adapter.outbox_root(owner), attempt)
        for plan in plans:
            if adapter.cancelled(owner):
                raise Cancelled('pair cancelled')
            arm = plan['arm']
            adapter.start_arm(owner, arm)
            for stage in plan['commands']:
                if deadline <= time.monotonic():
                    raise TimeoutError('job deadline')
                adapter.admission(deadline)
                adapter.checkpoint(arm, deadline)
                if stage['name'] != 'export':
                    adapter.vacancy_for_owner(owner, deadline)
                env = dict(os.environ, **plan['environment'])
                env.update(stage.get('environment_override', {}))
                with adapter.log(owner, arm, stage['name']) as log:
                    rc = run_owned(stage['argv'], deadline=deadline, cwd=plan['cwd'], env=env, stdout=log,
                                   cancelled=lambda: adapter.cancelled(owner))
                if rc != 0:
                    raise subprocess.CalledProcessError(rc, stage['argv'])
            if adapter.cancelled(owner):
                raise Cancelled('pair cancelled')
            result = adapter.check_outputs(owner, arm, plan)
            adapter.mirror_and_verify(owner, arm, result, deadline)
            outbox.queue(arm, 'END SUCCESS')
            finished.add(arm)
    except BaseException:
        if outbox is not None:
            for arm in ARMS:
                if arm not in finished:
                    outbox.queue(arm, 'ERROR')
        raise
    finally:
        # A release notice must never exist unless release actually succeeded.
        # Attempt terminal delivery even when release itself fails.
        try:
            adapter.release(owner, deadline)
        except BaseException:
            if outbox is not None:
                outbox.flush(adapter.send_notice, time.monotonic() + 60)
            raise
        if outbox is not None:
            outbox.queue('pair', 'RELEASE')
            pending = outbox.flush(adapter.send_notice, time.monotonic() + 60)
    return {'completed': list(ARMS), 'quality_equivalence': False, 'notices_pending': pending}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true', help='request admitted execution (currently fail-closed)')
    args = parser.parse_args()
    if args.execute:
        parser.exit(2, 'execution unavailable: trusted lead-lite lease/go and finite W680 owner/mirror adapters not connected\n')
    print(json.dumps({'mode': 'non-executing', 'ready': False,
                      'reason': 'trusted allocation and W680 owner/mirror adapters not connected'}))


if __name__ == '__main__':
    main()
