#!/usr/bin/env python3
"""Validate a separately admitted diagnostic trace offline; never admits or runs SC64."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

RAM = 8 * 1024 * 1024
STRICT_LIMIT = 7597480
TRAINED_EOS = 1  # Frozen D640 8K control ABI.
RECORDS = ('PROMPT', 'PREFILL', 'LOGITS', 'SAMPLE', 'TOKEN', 'GUARDS', 'STACK', 'DONE')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_pinned_json(path, expected, label):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == expected, f"{label} SHA mismatch")
    return json.loads(data)


def validate_link_and_oracle(identity, oracle):
    require(identity.get('host_only') is True and identity.get('trace_parity') is True
            and identity.get('trained_guards') is True and identity.get('stack_paint') is True
            and identity.get('validate_128') is False and identity.get('vocab_size') == 8192
            and oracle.get('cap') == 64, 'not a guarded cap64 traced trained link')
    for key in ('rom_sha256', 'elf_sha256'):
        require(re.fullmatch(r'[a-f0-9]{64}', identity.get(key, '')) is not None
                and identity[key] == oracle.get(key), key+' mismatch')
    export = identity.get('trained_export_manifest_sha256', '')
    require(re.fullmatch(r'[a-f0-9]{64}', export) is not None
            and export == oracle.get('trained_export_manifest_sha256'), 'trained export SHA mismatch')
    require(re.fullmatch(r'[a-f0-9]{64}', oracle.get('cart_sha256', '')) is not None
            and oracle['cart_sha256'] == identity.get('cart_tokenizer_sha256'), 'cart tokenizer SHA mismatch')
    require(re.fullmatch(r'[a-f0-9]{64}', oracle.get('bank_sha256', '')) is not None, 'invalid oracle bank SHA')


def validate(identity, oracle, capture, log, *, prompt_index):
    validate_link_and_oracle(identity, oracle)
    for key in ('rom_sha256', 'elf_sha256', 'bank_sha256'):
        require(oracle[key] == capture.get(key), key.removesuffix('_sha256')+' SHA mismatch')
    require(hashlib.sha256(log).hexdigest() == capture.get('log_sha256'), 'capture log SHA mismatch')
    require(log.endswith(b'\n'), 'torn final trace line')
    # The rendered answer can contain a partial UTF-8 token; record fields are ASCII.
    lines = log.decode('utf-8', errors='surrogateescape').split('\n')[:-1]
    require(not any(s.startswith(('ERROR,', 'VISITOR,STACK_ERROR')) for s in lines),
            'guest reported an error')
    records = tuple(f'VISITOR,{tag},' for tag in RECORDS)
    trace_indices = [i for i, line in enumerate(lines) if line.startswith(records)]
    trace = [lines[i] for i in trace_indices]
    require(bool(trace) and trace[0].startswith('VISITOR,PROMPT,'), 'missing or misordered prompt')
    ready = [i for i, line in enumerate(lines) if line.startswith('VISITOR,READY,')]
    require(any(i < trace_indices[0] for i in ready)
            and all(lines[i] == 'VISITOR,READY,synthetic=0'
                    and (i < trace_indices[0] or i > trace_indices[-1]) for i in ready),
            'missing or contradictory trained ready signal')
    prompt = trace[0].removeprefix('VISITOR,PROMPT,')
    entries = oracle['prompts']
    require(type(prompt_index) is int and 0 <= prompt_index < len(entries), 'prompt index outside pinned panel')
    entry = entries[prompt_index]
    require(entry['text'] == prompt and sum(r['text'] == prompt for r in entries) == 1,
            'observed prompt differs from pinned selector or is ambiguous')
    ids, steps = entry['prompt_ids'], entry['steps']
    require(bool(ids) and all(type(i) is int and 0 <= i < 8192 for i in ids), 'invalid oracle prompt IDs')
    require(entry['stop'] in ('CAP', 'EOS') and 0 < len(steps) <= 64
            and (entry['stop'] != 'CAP' or len(steps) == 64), 'invalid oracle terminal record')
    expected = [trace[0]] + [f'VISITOR,PREFILL,pos={i},in={token}' for i,token in enumerate(ids[:-1])]
    rendered, expected_prior = 0, ids[-1]
    for index, row in enumerate(steps):
        pos, prior, crc, token = (row[k] for k in ('pos','input_id','float_logit_crc32_be','output_id'))
        require(type(pos) is int and pos == len(ids)-1+index < 256
                and type(prior) is int and prior == expected_prior
                and type(token) is int and 0 <= token < 8192
                and re.fullmatch(r'[a-f0-9]{8}', crc) is not None, 'invalid oracle step')
        is_eos_terminal = entry['stop'] == 'EOS' and index+1 == len(steps)
        require((token == TRAINED_EOS) == is_eos_terminal, 'oracle EOS/control ABI mismatch')
        expected_prior = token
        expected.extend((f'VISITOR,LOGITS,pos={pos},in={prior},crc={crc}',
                         f'VISITOR,SAMPLE,pos={pos},id={token}'))
        if entry['stop'] != 'EOS' or index+1 != len(steps):
            expected.append(f'VISITOR,TOKEN,index={rendered},id={token},answer=')
            rendered += 1
    require(len(trace) == len(expected)+3, 'missing or extra parity/terminal records')
    # finish() cancels the model inside demo_tick, before the UI reports
    # the last committed token. EOS is sampled but never committed by the UI.
    guard_line = trace.pop(-4 if entry['stop'] == 'CAP' else -3)
    for line, exp in zip(trace, expected):
        require(line.startswith(exp) if exp.endswith(',answer=') else line == exp, 'parity mismatch: '+exp)
    guard = re.fullmatch(r'VISITOR,GUARDS,steps=(\d+),checks=(\d+),ok=1,peak=(\d+),heap_used=(\d+),heap_total=(\d+),samples=(\d+)', guard_line)
    require(guard is not None, 'guard summary missing or failed')
    progressed, checks, peak, used, arena, samples = map(int, guard.groups())
    require(progressed == len(ids)-1+len(steps) and checks == progressed+1
            and samples >= checks, 'missing guard checks or heap samples')
    linked = identity['link_rdram']
    reserve = linked['stack_reserve_bytes']
    require(reserve == 65536 and linked['heap_guard_bytes'] == 64
            and arena == linked['link_derived_heap_arena_bytes'] == RAM-linked['link_prefix_bytes']-reserve-64
            and 0 < used <= arena and peak == RAM-arena+used and peak <= STRICT_LIMIT, 'invalid guarded footprint')
    stack = re.fullmatch(r'VISITOR,STACK,initial_bytes=(\d+),painted_bytes=(\d+),observed_bytes=(\d+),paint_hit=([01])', trace[-2])
    require(stack is not None, 'stack paint missing')
    initial, painted, observed, hit = map(int, stack.groups())
    require(0 < initial and 0 < painted == reserve-64-2048-((initial+63)&~63)
            and initial <= observed < reserve-64
            and (observed > reserve-64-painted if hit else observed == initial),
            'invalid or bottom-edge stack watermark')
    done = re.fullmatch(r'VISITOR,DONE,reason=(EOS|Token cap),tokens=(\d+),wall_ticks=(\d+),ticks_per_sec=(\d+),rdram_highwater=(\d+)', trace[-1])
    require(done is not None and done[1] == ('EOS' if entry['stop'] == 'EOS' else 'Token cap')
            and int(done[2]) == rendered and int(done[3]) > 0 and int(done[4]) == 46875000
            and 0 < int(done[5]) <= STRICT_LIMIT, 'invalid UI terminal record')
    return dict(verdict='PASS_TRACE_CHECK_ONLY', rom_sha256=identity['rom_sha256'],
                elf_sha256=identity['elf_sha256'], bank_sha256=oracle['bank_sha256'],
                cart_sha256=oracle['cart_sha256'],
                trained_export_manifest_sha256=oracle['trained_export_manifest_sha256'],
                log_sha256=capture['log_sha256'], prompt_index=prompt_index, prompt=prompt, checked_outputs=len(steps),
                guarded_peak_bytes=peak, ui_peak_bytes=int(done[5]), stack_observed_bytes=observed,
                guard_checks=checks, stack_paint_hit=bool(hit),
                scope='Content and supplied capture identity only; no hardware or lease attestation')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('link_identity', 'oracle', 'capture', 'guest_log'):
        p.add_argument(name, type=Path)
    p.add_argument('--link-sha256', required=True, help='independently pinned link identity digest')
    p.add_argument('--oracle-sha256', required=True, help='independently pinned oracle digest')
    p.add_argument('--prompt-index', type=int, required=True, help='preselected oracle prompt index')
    a = p.parse_args()
    try:
        identity = read_pinned_json(a.link_identity, a.link_sha256, 'link identity')
        oracle = read_pinned_json(a.oracle, a.oracle_sha256, 'oracle')
        capture = json.loads(a.capture.read_bytes())
        result = validate(identity, oracle, capture, a.guest_log.read_bytes(), prompt_index=a.prompt_index)
    except (ValueError, OSError, TypeError, KeyError) as exc:
        print(f"No visitor parity receipt: {exc}", file=sys.stderr)
        return 2
    result.update(link_identity_sha256=a.link_sha256, oracle_sha256=a.oracle_sha256)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
