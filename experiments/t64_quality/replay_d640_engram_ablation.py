"""Bounded host-only INT4 Engram injection check, not a quality evaluation."""
import argparse
import json
import os
from pathlib import Path
import struct
import subprocess

from experiments.t64_quality.assemble_d640_mixed_q15 import file_sha, identity, pinned_json
from experiments.t64_quality.replay_d640_instruction_panel import (
    CHECKPOINT_SHA, EXPORT_SHA, TOKENIZER_SHA, configure_host, pinned, stop_for, validate_trace,
)
from experiments.t64_quality.replay_d640_mixed_q15 import CORE, build, change

PANEL_SHA = 'bd9cff045ea1fac3c857a2eee46049bafdecd3fc28feb662f29ee9670ad2e99c'
SOURCE_SHA = '763f0bca14741735025d6d9106b068592f498a7f36bc737bded5fc459f15b1b1'
INDICES = (0, 20, 60)
WRITEBACK = '    memcpy(g_state->x, xo, sizeof xo);'


def configure_bypass(src):
    return change(configure_host(src), WRITEBACK, '    /* Diagnostic: leave residual unchanged. */')


def run(export, prior, source_receipt, out):
    manifest = pinned_json(export/'manifest.json', EXPORT_SHA)
    archive = pinned_json(prior/'verified.json', PANEL_SHA)
    sources = pinned_json(source_receipt, SOURCE_SHA)['source_hashes']
    expected = (CHECKPOINT_SHA, TOKENIZER_SHA)
    for metadata in (manifest, archive):
        if (metadata['checkpoint_sha256'], metadata['tokenizer_sha256']) != expected:
            raise ValueError('wrong checkpoint or tokenizer')
    if archive['export_sha256'] != EXPORT_SHA or archive['source_receipt_sha256'] != SOURCE_SHA:
        raise ValueError('archive export/source identity mismatch')
    for name, record in manifest['files'].items():
        if Path(name).name != name:
            raise ValueError('invalid manifest name')
        identity(export/name, record['bytes'], record['sha256'])
    stage = prior/'stage'
    src = stage/'source'
    if {str(p.relative_to(src)): file_sha(p) for p in src.rglob('*') if p.is_file()} != sources:
        raise ValueError('archived source inventory mismatch')
    out.mkdir(mode=0o700)
    arms = {}
    for arm, configure in (('on', configure_host), ('bypass', configure_bypass)):
        path = out/arm
        path.mkdir()
        if build(stage, path, configure) != sources:
            raise ValueError('source drift during build')
        c = path/'source'/CORE/'host_engram_replay.c'
        arms[arm] = dict(host_sha256=file_sha(c), executable_sha256=file_sha(path/'replay'))
    pinned(out/'on'/'source'/CORE/'host_engram_replay.c', archive['configured_host_sha256'])
    on_src, bypass_src = [(out/a/'source'/CORE/'host_engram_replay.c').read_text() for a in arms]
    if bypass_src != change(on_src, WRITEBACK, '    /* Diagnostic: leave residual unchanged. */'):
        raise ValueError('unexpected differences between harnesses')

    rows = []
    for i in INDICES:
        (old,) = [r for r in archive['rows'] if r['index'] == i and r['mode'] == 't75']
        original = prior/'full'/f'{i:03d}-t75'
        wire = original/'prompt.bin'
        for file, key in [('prompt.bin','prompt'), ('trace.txt','trace'), ('logits.q6','q6')]:
            pinned(original/file, old[key+'_sha256'])
        buf = wire.read_bytes()
        magic, n, cap, mode = struct.unpack_from('>8sIII', buf)
        prompt = list(struct.unpack(f'>{n}H', buf[20:]))
        if magic != b'T64PRM02' or mode != 0 or n != old['prompt_tokens'] or cap != old['cap']:
            raise ValueError('archived prompt format mismatch')
        result = dict(index=i, id=old['id'], prompt_sha256=old['prompt_sha256'])
        traces = {}
        for arm in arms:
            path = out/arm/f'{i:03d}'
            path.mkdir()
            q6 = path/'logits.q6'
            proc = subprocess.run([out/arm/'replay', export/'x5_resident.bin', wire,
                                   export/'engram_kv_fused.bin', export/'engram_norms.bin',
                                   export/'sol11_bank.bin', 'legacy', q6],
                                  env={**os.environ, 'T64_G3_ASSETS': str(export)},
                                  check=True, timeout=600, text=True, capture_output=True)
            if proc.stderr != 'packed_calls=0\n':
                raise ValueError('unexpected dispatch in retained INT4 harness')
            trace = path/'trace.txt'
            trace.write_text(proc.stdout)
            ids = validate_trace(proc.stdout, q6, prompt, cap, mode)
            trace_rows = [line.split() for line in proc.stdout.splitlines()]
            traces[arm] = trace_rows
            changed = sum(r[4] != r[7] for r in trace_rows)
            if (arm == 'bypass' and changed) or (arm == 'on' and not changed):
                raise ValueError('unexpected Engram residual write behavior')
            if arm == 'on':
                pinned(trace, old['trace_sha256'])
                pinned(q6, old['q6_sha256'])
            result[arm] = dict(ids=ids, stop=stop_for(ids), residual_changes=changed,
                               trace_sha256=file_sha(trace), q6_sha256=file_sha(q6))
        if traces['on'][0][5:7] != traces['bypass'][0][5:7]:
            raise ValueError('first shared-history step has different Engram K/V CRCs')
        result['first_sampled_id_difference'] = next(
            (j for j, (a, b) in enumerate(zip(result['on']['ids'], result['bypass']['ids'])) if a != b), None)
        result['first_float_logit_crc_difference'] = next(
            (j for j, (a, b) in enumerate(zip(traces['on'], traces['bypass'])) if a[3] != b[3]), None)
        rows.append(result)
    receipt = dict(schema='tensor64.d640-int4-host-engram-ablation.v1',
                   checkpoint_sha256=CHECKPOINT_SHA, export_sha256=EXPORT_SHA,
                   panel_sha256=PANEL_SHA, source_receipt_sha256=SOURCE_SHA, arms=arms, rows=rows)
    (out/'receipt.json').write_text(json.dumps(receipt, indent=2, sort_keys=True)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('export', 'prior', 'source_receipt', 'out'):
        parser.add_argument(arg, type=lambda path: Path(path).resolve())
    run(**vars(parser.parse_args()))
