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
