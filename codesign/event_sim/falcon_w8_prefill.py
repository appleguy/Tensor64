"""Offline startup-to-first-output traffic for the pinned Falcon W8 source.

Uses the same bank/command geometry as the steady-state lowering. TestFS
reports requested bytes only. No DFS internals, I/O timing, or execution.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import struct

from .falcon_w8_source_tick import BANK_SHA, SOURCE_REV, VOCAB, card_commands, entries, lower

PROMPT_BYTES = 48 + 4 + 4 * 64
PARAM_BYTES = (24 * (512 * 2 + 896 * 5 + 24 * 3) + 512) * 4


def read_count(offset, length):
    ops = card_commands(offset, length)
    return Counter(reads=1, payload_bytes=length, sector_bytes=sum(n * 512 for _, n, _, _ in ops),
                   commands=len(ops), bounce_copy_bytes=sum(n for _, _, direct, n in ops if not direct))


def model(bank):
    tensors = entries(bank)
    directory, count, params, tok, _, prompt, n_prompts = struct.unpack_from('>7I', bank, 52)
    if params + PARAM_BYTES > tok or tok >= prompt or prompt + n_prompts * PROMPT_BYTES > tensors[0].offset:
        raise ValueError('unexpected startup regions')
    pre_init = read_count(0, 256) + read_count(directory, count * 32) + read_count(params, PARAM_BYTES)
    table = []
    for j in range(n_prompts):
        start = prompt + j * PROMPT_BYTES
        n = struct.unpack_from('>I', bank, start + 48)[0]
        if not 0 < n < 64:
            raise ValueError('bank prompt outside declared context')
        ids = struct.unpack_from(f'>{n}I', bank, start + 52)
        if any(k >= VOCAB for k in ids):
            raise ValueError('bad prompt ID')
        table.append((start, ids))
        pre_init.update(read_count(start, PROMPT_BYTES))
    # sd_run_layer(P) applies each body slab to all P inputs before releasing it.
    # sd_head_greedy sees only the last activation; use the single-token body/head totals.
    parts = lower(tensors, 0)['sections']
    slab = tensors[0]
    report = []
    for j, (start, ids) in enumerate(table):
        for cap in (1, len(ids)):
            report.append(first_output(tensors, parts, start, j, ids[:cap], slab))
    off = struct.unpack_from(f'>{VOCAB+1}I', bank, tok + 8)
    pool = tok + 8 + 4 * (VOCAB+1)
    display = Counter()
    for j, (a, b) in enumerate(zip(off, off[1:])):
        display_read = read_count(tok + 8 + 4 * j, 8)
        if a < b <= a+48:
            display_read.update(read_count(pool+a, (b-a+15) & ~15))
        display[(display_read['payload_bytes'], display_read['sector_bytes'], display_read['commands'])] += 1
    return dict(source_commit=SOURCE_REV, bank_sha256=BANK_SHA,
                evidence='STATIC_NOMINAL_REQUESTS; raw SD assumes aligned caller and no retry; TestFS payload only',
                startup_before_smol_init=dict(pre_init), prompt_rows=report,
                token_piece_read_histogram=[dict(payload_bytes=x, sector_bytes=y, commands=z, ids=n)
                                            for (x, y, z), n in sorted(display.items())])


def first_output(tensors, parts, start, index, ids, head):
    embed = Counter()
    for k in ids:
        embed.update(read_count(head.offset + (k // head.slab_rows) * head.slab_bytes, head.slab_bytes))
    transfer = Counter()
    fields = ('payload_bytes', 'sector_bytes', 'commands', 'bounce_copy_bytes')
    for name in ('body', 'head'):
        transfer.update({k: parts[name][k] for k in fields})
    transfer['reads'] = sum(t.count for t in tensors)
    return dict(prompt_index=index, prompt_tokens=len(ids), after_init_before_prompt=dict(read_count(start, PROMPT_BYTES)),
                prefill_embedding=dict(embed), prefill_body_and_head=dict(transfer),
                prefill_before_token_piece=dict(embed + transfer),
                prefill_body_padded_macs=parts['body']['macs'] * len(ids),
                prefill_head_padded_macs=parts['head']['macs'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('bank', type=Path)
    a = ap.parse_args()
    print(json.dumps(model(a.bank.read_bytes()), indent=2, sort_keys=True))
