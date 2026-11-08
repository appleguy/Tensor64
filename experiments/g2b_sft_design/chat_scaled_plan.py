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
    stream, pair_boundaries = [], set()
    for epoch in range(1, 5):
        for n, u in pairs:
            if remaining[n] >= epoch:
                stream.append(n)
                pair_boundaries.add(len(stream))  # boundary between pair members
                stream.append(u)
        stream.extend(rid for rid in singles if remaining[rid] >= epoch)
    windows = len(stream)
    updates = windows // windows_per_update
    skip = updates < minimum_updates
    used_windows = 0 if skip else updates * windows_per_update
    if used_windows in pair_boundaries and used_windows:
        raise ValueError('full-update boundary splits an SFT voice pair')
    selected = stream[:used_windows]
    selected_uses = {rid: 0 for rid in by_id}
    for rid in selected:
        selected_uses[rid] += 1
    # Reserve only the selected complete-update prefix. Paired excess and the
    # unselected tail remain eligible for decay without harming this plan.
    for rid, count in selected_uses.items():
        if prior_exposures.get(rid, 0) + count > 4:
            raise ValueError('SFT reservation exceeds cumulative record cap')
    encoded = json.dumps(selected, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    return {'schema': 't64-g2b-chat-scaled-plan-v1', 'status': 'skipped' if skip else 'planned',
            'available_windows': windows, 'selected_windows': used_windows,
            'dropped_windows': windows - used_windows, 'updates': 0 if skip else updates,
            'warmup': 0 if skip else min(128, math.ceil(updates / 10)),
            'valid_targets': sum(by_id[rid] for rid in selected),
            'reservation': selected_uses, 'window_record_ids': selected,
            'window_stream_sha256': hashlib.sha256(encoded).hexdigest()}
