import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from check_trained_visitor_trace import RAM, validate


def panel(stop):
    identity = dict(host_only=True, trace_parity=True, trained_guards=True, stack_paint=True, validate_128=False,
                    vocab_size=8192, trained_export_manifest_sha256='e'*64, rom_sha256='a'*64, elf_sha256='b'*64, cart_tokenizer_sha256='d'*64)
    prefix, reserve, used = 1430000, 65536, 5400000
    arena = RAM-prefix-reserve-64
    peak = RAM-arena+used
    identity['link_rdram'] = dict(link_prefix_bytes=prefix, stack_reserve_bytes=reserve,
                                 heap_guard_bytes=64, link_derived_heap_arena_bytes=arena)
    steps = 64 if stop == 'CAP' else 2
    rows = [dict(pos=i+1, input_id=6 if i == 0 else 7, output_id=1 if stop == 'EOS' and i == 1 else 7,
                 float_logit_crc32_be='1234abcd') for i in range(steps)]
    oracle = dict(trained_export_manifest_sha256='e'*64, rom_sha256='a'*64, elf_sha256='b'*64, bank_sha256='c'*64, cart_sha256='d'*64, cap=64,
                  prompts=[dict(text='Test?', prompt_ids=[5,6], steps=rows, stop=stop)])
    capture = dict(rom_sha256='a'*64, elf_sha256='b'*64, bank_sha256='c'*64)
    log = ['VISITOR,READY,synthetic=0', 'VISITOR,PROMPT,Test?', 'VISITOR,PREFILL,pos=0,in=5']
    for i, row in enumerate(rows):
        log += [f"VISITOR,LOGITS,pos={row['pos']},in={row['input_id']},crc=1234abcd",
                f"VISITOR,SAMPLE,pos={row['pos']},id={row['output_id']}"]
        is_last = i == steps-1
        if is_last:
            log += [f'VISITOR,GUARDS,steps={steps+1},checks={steps+2},ok=1,peak={peak},heap_used={used},heap_total={arena},samples={steps+3}']
        if not is_last or stop == 'CAP':
            log += [f'VISITOR,TOKEN,index={i},id=7,answer=a']
    log += ['VISITOR,STACK,initial_bytes=832,painted_bytes=62592,observed_bytes=17152,paint_hit=1']
    reason, rendered = ('Token cap', steps) if stop == 'CAP' else ('EOS', steps-1)
    log += [f'VISITOR,DONE,reason={reason},tokens={rendered},wall_ticks=123,ticks_per_sec=46875000,rdram_highwater={peak}']
    return identity, oracle, capture, ('\n'.join(log)+'\n').encode()


@pytest.mark.parametrize('stop', ['CAP', 'EOS'])
def test_trace_with_final_sampler_and_teardown(stop):
    link, oracle, capture, log = panel(stop)
    capture['log_sha256'] = hashlib.sha256(log).hexdigest()
    assert validate(link, oracle, capture, log, prompt_index=0)['checked_outputs'] == (64 if stop == 'CAP' else 2)


@pytest.mark.parametrize('before,after,reason', [
    (b'crc=1234abcd', b'crc=00000000', 'parity mismatch'),
    (b'PREFILL,pos=0,in=5', b'PREFILL,pos=0,in=3', 'parity mismatch'),
    (b'SAMPLE,pos=2,id=7', b'SAMPLE,pos=2,id=8', 'parity mismatch'),
    (b'checks=66', b'checks=65', 'missing guard'),
    (b'ok=1', b'ok=0', 'guard summary'),
    (b'observed_bytes=17152', b'observed_bytes=65472', 'bottom-edge'),
    (b'heap_used=5400000', b'heap_used=1400000', 'guarded footprint'),
    (b'VISITOR,DONE,', b'VISITOR,PARTIAL,', 'missing or extra'),
])
def test_fail_closed(before, after, reason):
    link, oracle, capture, log = panel('CAP')
    assert before in log
    log = log.replace(before, after, 1)
    capture['log_sha256'] = hashlib.sha256(log).hexdigest()
    with pytest.raises(ValueError, match=reason):
        validate(link, oracle, capture, log, prompt_index=0)


def test_unbound_capture():
    link, oracle, capture, log = panel('EOS')
    capture['log_sha256'] = hashlib.sha256(log).hexdigest()
    capture['bank_sha256'] = 'f'*64
    with pytest.raises(ValueError, match='bank SHA mismatch'):
        validate(link, oracle, capture, log, prompt_index=0)

def test_reordered_ready_and_torn_terminal_are_not_accepted():
    link, oracle, capture, log = panel('CAP')
    ready, rest = log.split(b'\n', 1)
    # Real menu heartbeats may repeat outside the live interval.
    for valid in (ready+b'\n'+log, log+ready+b'\n'):
        capture['log_sha256'] = hashlib.sha256(valid).hexdigest()
        assert validate(link, oracle, capture, valid, prompt_index=0)['checked_outputs'] == 64
    for bad, message in ((rest+ready+b'\n', 'ready signal'), (log[:-1], 'torn final')):
        capture['log_sha256'] = hashlib.sha256(bad).hexdigest()
        with pytest.raises(ValueError, match=message):
            validate(link, oracle, capture, bad, prompt_index=0)


def test_panel_selector_and_export_cannot_drift():
    link, oracle, capture, log = panel('CAP')
    capture['log_sha256'] = hashlib.sha256(log).hexdigest()
    oracle['prompts'].append(dict(oracle['prompts'][0], text='Not this prompt'))
    with pytest.raises(ValueError, match='pinned selector'):
        validate(link, oracle, capture, log, prompt_index=1)
    oracle['trained_export_manifest_sha256'] = 'f'*64
    with pytest.raises(ValueError, match='export SHA'):
        validate(link, oracle, capture, log, prompt_index=0)


@pytest.mark.parametrize('stop,step,token', [('EOS', 1, 2), ('CAP', 63, 1), ('EOS', 0, 1)])
def test_eos_must_be_the_actual_control_and_only_terminal(stop, step, token):
    link, oracle, capture, log = panel(stop)
    capture['log_sha256'] = hashlib.sha256(log).hexdigest()
    oracle['prompts'][0]['steps'][step]['output_id'] = token
    with pytest.raises(ValueError, match='EOS/control ABI'):
        validate(link, oracle, capture, log, prompt_index=0)


def test_cli_rejects_edited_reference_even_if_rom_and_bank_match(tmp_path):
    link, oracle, capture, log = panel('CAP')
    capture['log_sha256'] = hashlib.sha256(log).hexdigest()
    files = [tmp_path / name for name in ('link', 'oracle', 'capture', 'log')]
    for path, data in zip(files, [json.dumps(x).encode() for x in (link, oracle, capture)] + [log]):
        path.write_bytes(data)
    script = Path(__file__).with_name('check_trained_visitor_trace.py')
    cmd = [sys.executable, str(script), *map(str, files), '--prompt-index', '0',
           '--link-sha256', hashlib.sha256(files[0].read_bytes()).hexdigest(),
           '--oracle-sha256', hashlib.sha256(files[1].read_bytes()).hexdigest()]
    good = subprocess.run(cmd, capture_output=True, check=True)
    assert json.loads(good.stdout)['checked_outputs'] == 64
    files[1].write_bytes(files[1].read_bytes()+b'\n')
    bad = subprocess.run(cmd, capture_output=True)
    assert bad.returncode == 2 and not bad.stdout and b'oracle SHA mismatch' in bad.stderr
