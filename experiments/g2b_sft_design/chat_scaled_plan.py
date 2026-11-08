"""Build a deterministic, cap-respecting SFT reservation at branch hold.

Planning only: production must bind this to the actual checkpoint, admission
bundle, decay sampler and trainer before this is a launchable policy.
"""
from __future__ import annotations

import hashlib
import json
import math


def plan(records, prior_exposures, *, windows_per_update=512, minimum_updates=16):
    """Return epoch-ordered complete-record windows and per-record reservation.

    records is a sequence of {record_id, n_labels, optional pair_id, voice}.
    The caller must authenticate membership, tokenization and prior exposures.
    Pair partners are kept together and receive equal additional uses.
    """
    if (type(windows_per_update) is not int or windows_per_update < 1
            or type(minimum_updates) is not int or minimum_updates < 1
            or not isinstance(prior_exposures, dict)):
        raise ValueError('invalid SFT plan geometry or exposure map')
    by_id, groups = {}, {}
    for row in records:
        if not isinstance(row, dict):
            raise ValueError('invalid SFT record')
        rid, labels = row.get('record_id'), row.get('n_labels')
        if not isinstance(rid, str) or not rid or rid in by_id or type(labels) is not int or labels < 1:
            raise ValueError('invalid or duplicate SFT record')
        pair, voice = row.get('pair_id'), row.get('voice')
        if pair is not None or voice is not None:
            if not isinstance(pair, str) or not pair or voice not in ('neutral', 'ultra'):
                raise ValueError('invalid SFT pair metadata')
            group = groups.setdefault(pair, {})
            if voice in group:
                raise ValueError('duplicate SFT pair voice')
            group[voice] = rid
        by_id[rid] = labels
    for rid, count in prior_exposures.items():
        if not isinstance(rid, str) or not rid or type(count) is not int or not 0 <= count <= 4:
            raise ValueError('invalid prior chat exposures')
    if any(set(group) != {'neutral', 'ultra'} for group in groups.values()):
        raise ValueError('incomplete SFT voice pair')
    remaining = {rid: 4 - prior_exposures.get(rid, 0) for rid in by_id}
    paired = set()
    pairs = []
    for key in sorted(groups):
        n, u = groups[key]['neutral'], groups[key]['ultra']
        paired.update((n, u))
        count = min(remaining[n], remaining[u])
        remaining[n] = remaining[u] = count
        pairs.append((n, u))
    singles = sorted(set(by_id) - paired)
    stream, pair_boundaries = [], {}
    for epoch in range(1, 5):
        for n, u in pairs:
            if remaining[n] >= epoch:
                stream.append(n)
                pair_boundaries[len(stream)] = (n, u)  # boundary between pair members
                stream.append(u)
        stream.extend(rid for rid in singles if remaining[rid] >= epoch)
    windows = len(stream)
    updates = windows // windows_per_update
    skip = updates < minimum_updates
    used_windows = 0 if skip else updates * windows_per_update
    split = pair_boundaries.get(used_windows) if used_windows else None
    selected = stream[:used_windows]
    selected_uses = {rid: 0 for rid in by_id}
    for rid in selected:
        selected_uses[rid] += 1
    reservation = dict(selected_uses)
    # A split mate must remain below four until the final selected partner is
    # drawn: paired eligibility requires both records to have remaining room.
    if split:
        reservation[split[1]] += 1
    for rid, count in reservation.items():
        if prior_exposures.get(rid, 0) + count > 4:
            raise ValueError('SFT reservation exceeds cumulative record cap')
    encoded = json.dumps(selected, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    return {'schema': 't64-g2b-chat-scaled-plan-v1', 'status': 'skipped' if skip else 'planned',
            'available_windows': windows, 'selected_windows': used_windows,
            'dropped_windows': windows - used_windows, 'updates': 0 if skip else updates,
            'warmup': 0 if skip else min(128, math.ceil(updates / 10)),
            'valid_targets': sum(by_id[rid] for rid in selected),
            'reservation': reservation, 'selected_uses': selected_uses,
            'split_pair': None if split is None else {'first': split[0], 'dropped_mate': split[1],
                'first_uses': selected_uses[split[0]], 'mate_uses': selected_uses[split[1]]},
            'window_record_ids': selected,
            'window_stream_sha256': hashlib.sha256(encoded).hexdigest()}


def plan_branch(replay, sft_manifest, sft_store, decay_store, tokenizer):
    """Plan against a restored stable replay and checked phase stores.

    This helper is not a branch finalizer: the caller must pin the original
    checkpoint and admitted branch bundle and bind this output to execution.
    """
    import numpy as np
    if replay.phase != 'stable' or sft_manifest.get('phase') != 'sft':
        raise ValueError('SFT reservation requires a stable hold and SFT manifest')
    if not sft_store.extends(decay_store):
        raise ValueError('SFT store must extend decay store')
    if replay._chat is not None and not decay_store.extends(replay._chat.store):
        raise ValueError('decay store must extend stable store')
    # Reuse the real production consumer's source/token/identity checks and
    # paired-question/grounding validation before making any reservation.
    replay._chat_view(sft_manifest, tokenizer, sft_store)
    replay._sft_pairs(sft_manifest, sft_store)
    prior = {}
    if replay._chat is not None:
        for i in np.flatnonzero(replay._chat.exposures):
            row = replay._chat.store.get_ordinal(int(i))
            prior[row['record_id']] = int(replay._chat.exposures[int(i)])
    records = []
    for record in sft_manifest['records']:
        row = sft_store.get(record['record_id'])
        item = {'record_id': record['record_id'], 'n_labels': row['n_labels']}
        if 'pair_id' in record or 'voice' in record:
            item.update(pair_id=record.get('pair_id'), voice=record.get('voice'))
        records.append(item)
    result = plan(records, prior)
    limits = np.full(decay_store.count, 4, dtype=np.uint8)
    for rid, count in result['reservation'].items():
        found = decay_store._db.execute('SELECT rowid FROM chat WHERE record_id=?', (rid,)).fetchone()
        if found is not None:
            ordinal = int(found[0]) - 1
            limits[ordinal] = 4 - count
            if prior.get(rid, 0) > int(limits[ordinal]):
                raise ValueError('reservation exceeds available decay capacity')
    return result, limits


def checkpoint_selection(updates):
    """Lead continuation 18: bind candidate boundaries before SFT starts."""
    if type(updates) is not int or updates < 0:
        raise ValueError('invalid SFT update count')
    if not updates:
        return {'kind': 'final_main', 'sft_updates': []}
    return {'kind': 'post_sft', 'sft_updates': sorted({(updates * n + 3) // 4 for n in (1, 2, 3, 4)})}

