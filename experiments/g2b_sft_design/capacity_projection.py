"""Illustrative valid-target capacity scenarios, not a replay or admission.

Actual phase membership, record lengths, masks, RNG and four-use exhaustion
are only known during replay. The aggregate scenario deliberately assumes every
input slot is a valid target and the same pool is eligible in every phase.
"""
import numpy as np


def general_capacity(lengths, seq_len):
    lengths = np.asarray(lengths, dtype=np.int64)
    if lengths.ndim != 1 or not len(lengths) or np.any(lengths < 1) or type(seq_len) is not int or seq_len < 2:
        raise ValueError('invalid general store lengths or sequence length')
    full, tail = np.divmod(lengths - 1, seq_len)
    retained = (tail > 0) & (tail * 20 >= seq_len * 19)
    windows = int(np.sum(full + retained, dtype=np.int64))
    labels = int(np.sum(full * seq_len + np.where(retained, tail, 0), dtype=np.int64))
    if not windows or not labels:
        raise ValueError('general store has no eligible windows')
    return windows, labels


def scenario(unique_labels, general_labels, *, general_only=True):
    if type(unique_labels) is not int or unique_labels < 0 or type(general_labels) is not int or general_labels <= 0:
        raise ValueError('invalid label counts')
    slots = 32 * 256 * 16
    phases = [('stable', 19465 * slots, (0, 1) if general_only else (5, 100)),
              ('decay', 3435 * slots, (61, 120) if general_only else (225, 1000)),
              ('sft', 1280 * slots, (1, 1))]
    remaining = unique_labels * 4
    output = {}
    for name, total, (num, den) in phases:
        target = total * num // den
        chat = min(target, remaining)
        remaining -= chat
        general = total - chat
        output[name] = {'nominal_valid_targets': total, 'chat_targets': chat,
                        'general_targets': general, 'chat_share': chat / total,
                        'general_share': general / total}
    total_general = sum(v['general_targets'] for v in output.values())
    return {'assumptions': 'illustrative: all input slots valid; identical fully eligible chat pool in every phase; greedy phase allocation; ignores record granularity, pairing and RNG',
            'unique_chat_labels': unique_labels, 'per_record_exposures': 'unknown without records and replay; at most 4',
            'chat_label_uses': unique_labels * 4 - remaining, 'general_unique_eligible_labels': general_labels,
            'general_epoch_equivalents': total_general / general_labels,
            'scenario_exceeds_general_four_epoch_cap': total_general > 4 * general_labels, 'phases': output}


def conservative_plan(windows, labels, unique_chat_labels=None, *, stable_general_only=False):
    """Bound demand without assuming future chat actually remains eligible.

    Every packed row could consume one full general window. This is deliberately
    conservative: chat labels and their masking cannot reduce the upper bound
    unless phase-specific membership and prior exposures are fixed.
    """
    if any(type(v) is not int or v <= 0 for v in (windows, labels)):
        raise ValueError('invalid general capacity')
    if unique_chat_labels is not None and (type(unique_chat_labels) is not int or unique_chat_labels < 0):
        raise ValueError('invalid unique chat label count')
    rows_per_update, seq_len, sft_updates = 32 * 16, 256, 1280
    # 85/15 split is exact for an update count divisible by 20.
    max_by_windows = 4 * windows // rows_per_update - sft_updates
    max_by_labels = 4 * labels // (rows_per_update * seq_len) - sft_updates
    updates = min(22900, (min(max_by_windows, max_by_labels) // 20) * 20)
    if updates < 120:
        raise ValueError('general four-use capacity cannot fit a valid main schedule')
    stable = updates * 17 // 20
    decay = updates - stable
    budgets = {'stable': stable, 'decay': decay, 'sft': sft_updates}
    bounds = {}
    for phase, count in budgets.items():
        slots = count * rows_per_update * seq_len
        chat_upper = slots if unique_chat_labels is None or (phase == 'stable' and not stable_general_only) else min(slots, 4 * unique_chat_labels)
        if phase == 'stable' and stable_general_only:
            chat_upper = 0
        chat_share = [0, 0] if phase == 'stable' and stable_general_only else [0, 1]
        general_share = [1, 1] if phase == 'stable' and stable_general_only else [0, 1]
        bounds[phase] = {'updates': count, 'valid_chat_targets': [0, chat_upper],
                         'valid_general_targets': [0, slots], 'chat_record_exposures': [0, 4],
                         'chat_share_bounds_given_valid_targets': chat_share,
                         'general_share_bounds_given_valid_targets': general_share,
                         'general_epoch_bounds': [0, slots / labels]}
    total_slots = sum(budgets.values()) * rows_per_update * seq_len
    return {'schema': 't64-g2b-conservative-capacity-v1', 'method': 'worst-case all general; chat minimum zero',
            'future_chat_unique_labels': unique_chat_labels,
            'future_chat_assumption': 'given upper bound, not evidence of admission' if unique_chat_labels is not None else 'unknown',
            'stable_general_only': stable_general_only,
            'general_eligible_windows': windows, 'general_eligible_labels': labels,
            'general_window_draw_bounds': [0, sum(budgets.values()) * rows_per_update],
            'general_target_bounds': [0, total_slots], 'general_epoch_bounds': [0, total_slots / labels],
            'phases': bounds, 'main_updates': updates, 'branch_step': stable,
            'reduced_data_exposure': updates < 22900}


def chat_scaled_candidate(unique_labels, valid_targets_per_update):
    """Arithmetic candidate only; not admission or an executable SFT contract."""
    if type(unique_labels) is not int or unique_labels < 0 or type(valid_targets_per_update) is not int or valid_targets_per_update <= 0:
        raise ValueError('invalid chat-scaled capacity input')
    targets = 4 * unique_labels
    updates = (targets + valid_targets_per_update - 1) // valid_targets_per_update
    return {'sft_policy': 'chat-scaled', 'sft_target_labels': targets, 'sft_updates': updates,
            'sft_warmup': min(128, updates // 10), 'decay_chat_targets': 0,
            'status': 'arithmetic-only-not-launchable'}


def bind_stable_record_bounds(plan, manifest, chat_store):
    """Add per-record safe bounds from the actual immutable stable chat store."""
    from experiments.g2b_sft_design.templates import EOS, IGNORE
    records = manifest.get('records', [])
    if records and chat_store is None:
        raise ValueError('stable manifest lacks chat token store')
    bounds, seen, total = [], set(), 0
    for record in records:
        rid = record['record_id']
        if rid in seen:
            raise ValueError('duplicate stable chat record')
        seen.add(rid)
        try:
            token_row = chat_store.get(rid)
        except KeyError as exc:
            raise ValueError('stable chat record missing from store') from exc
        labels = [v for v in token_row['labels'] if v != IGNORE]
        if (token_row['source_id'] != record['source_id'] or len(labels) != token_row['n_labels']
                or labels.count(EOS) != 1):
            raise ValueError('stable chat record label metadata mismatch')
        total += len(labels)
        bounds.append({'record_id': rid, 'unique_valid_targets': len(labels),
                       'exposures': [0, 4], 'valid_target_uses': [0, 4 * len(labels)]})
    plan['stable_records'] = sorted(bounds, key=lambda row: row['record_id'])
    if not bounds:
        plan['phases']['stable']['chat_share_bounds_given_valid_targets'] = [0, 0]
        plan['phases']['stable']['general_share_bounds_given_valid_targets'] = [1, 1]
    plan['phases']['stable']['valid_chat_targets'][1] = min(
        plan['phases']['stable']['valid_chat_targets'][1], 4 * total)
    return plan
