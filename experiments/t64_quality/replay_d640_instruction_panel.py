"""Trace the retained D640 seed-1997 CE INT4 export on the exact fixed95 prompts.

Host only, does not use Python model weights or claim console equivalence. The
archived Python review has stop labels and decoded text, but no sampled IDs.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import json
import os
from pathlib import Path
import re
import struct
import subprocess

import numpy as np

from experiments.g2b_sft_design.templates import ASSISTANT, BOS, EOS, EOT, USER, load_tokenizer, text_ids
from experiments.t64_quality.assemble_d640_mixed_q15 import file_sha, identity, pinned_json
from experiments.t64_quality.replay_d640_mixed_q15 import CORE, build, change

EXPORT_SHA = '8015c65f2db8fd346185ca9a04627ea1c3d6809ba625650e20c493f86130e6e1'
CHECKPOINT_SHA = '38e4c26963dd0e4c3d0a7178edfad1e6d66f423c399646028ada84b2c3ae78e3'
TOKENIZER_SHA = '27ac228a3eb01c8935f70d715d4c0550a16afb563325157b7bf3e5742919c611'
OLD_ANSWERS_SHA = 'ade5d3d5518c00aebac891559ae5361b7dac99626294c6277f74b38c6d32471f'
FIXED_SHA = '1e8b5f752c862b684f54eb37da274188d140510c8f7172f2f6692bb616428a13'
GATE_SHA = '3851eb81335519921b70c281eb11b2a99d737e6a08119526e4039e704fcaaa53'
ROOT = Path(__file__).resolve().parents[2]
GATE = ROOT/'experiments/g2b_evaluation_v1/gate_panel.jsonl'


def configure_host(src):
    # Versioned one-prompt wire: magic, count, cap, sampler (0 T75, 1 greedy), BE16 IDs.
    src = change(src, 'if (!weights || !prompts || !fused || !norms || !sustained_bank || E_CTX < 255 || pn < 276 || memcmp(prompts, "T64PRM01", 8) ||\n'
                 '        rd32be(prompts + 8) != 1 || rd32be(prompts + 12) != 1 || rd32be(prompts + 16) != 128) return 3;',
                 '''if (!weights || !prompts || !fused || !norms || !sustained_bank ||
        pn < 22 || memcmp(prompts, "T64PRM02", 8)) return 3;
    const unsigned n=rd32be(prompts+8), cap=rd32be(prompts+12), mode=rd32be(prompts+16);
    if (!n || n>E_CTX || pn!=20+2*n || !cap || cap>E_CTX-n+1 || mode>1) return 3;
    unsigned sampled=0;''')
    for old, new in [
        ('memcpy(sustained_ids, prompts + 20, 256);', 'memcpy(sustained_ids, prompts + 20, 2*n);'),
        ('i<128;i++', 'i<n;i++'),
        ('pos<255;', 'pos<n+cap-1;'),
        ('id,pos>=127)', 'id,pos>=n-1)'),
        ('if (pos>=127)', 'if (pos>=n-1)'),
        ('            unsigned chosen;\n            if (!t64_t75_select(&g3_t75,s.q6,E_VOCAB,&chosen) ||\n                !t64_t75_observe(&g3_t75,chosen)) return 13;',
         '''            unsigned chosen=0;
            if (!mode) {
                if (!t64_t75_select(&g3_t75,s.q6,E_VOCAB,&chosen)) return 13;
            } else {
                for (unsigned i=1;i<E_VOCAB;++i) if (s.q6[i]>s.q6[chosen]) chosen=i;
            }
            if (!t64_t75_observe(&g3_t75,chosen)) return 13;'''),
        ('unsigned out=pos-127;', 'unsigned out=sampled++;'),
        ('''            sustained_ids[2*(pos+1)]=(uint8_t)((unsigned)token>>8);
            sustained_ids[2*(pos+1)+1]=(uint8_t)token;''',
         '''            if (sampled < cap && pos+1 < E_CTX) {
                sustained_ids[2*(pos+1)]=(uint8_t)((unsigned)token>>8);
                sustained_ids[2*(pos+1)+1]=(uint8_t)token;
            }'''),
        ('g_crc[3],g_rewritten);\n        }','g_crc[3],g_rewritten);\n            if (chosen==1 || chosen==2) break;\n        }'),
        ('if (s.pos != 255)', 'if (!sampled || s.pos != n+sampled-1)'),
    ]:
        src = change(src, old, new)
    return src


def pinned(path, sha):
    if file_sha(path) != sha:
        raise ValueError(f'{path.name}: SHA mismatch')


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def validate_panel(gate, fixed, old):
    gate_ids = {r['id'] for r in gate}
    panel = [(r['id'], r['question'], r['neutral_reference'], r['answer_cap_tokens'], 'gate') for r in gate]
    panel += [(r['id'], r['question'], r['answer'], 64, 'fixed95') for r in fixed if r['id'] not in gate_ids]
    archived = [(r['id'], r['question'], r['reference'], r['cap'], r['set']) for r in old]
    if panel != archived or len(panel) != 95 or len({row[0] for row in panel}) != 95:
        raise ValueError('frozen panel/archived record mismatch')


def stop_for(ids):
    return {EOS: 'eos', EOT: 'eot'}.get(ids[-1], 'cap')


def validate_trace(trace, q6_path, prompt, cap, mode):
    lines = trace.splitlines()
    trace = [r.split() for r in lines]
    pattern = r'[0-9]+ [0-9]+ [0-9]+(?: [0-9a-f]{8}){5} [0-9]+'
    if not 0 < len(trace) <= cap or any(not re.fullmatch(pattern, line) for line in lines):
        raise ValueError('incomplete native trace')
    tokens = [int(r[2]) for r in trace]
    if (any(not 0 <= t < 8192 for t in tokens) or
        any(t in (EOS, EOT) for t in tokens[:-1]) or
        (stop_for(tokens) == 'cap' and len(tokens) != cap)):
        raise ValueError('invalid stop or token ID')
    if q6_path.stat().st_size != len(trace)*8192*4:
        raise ValueError('Q6 trace size mismatch')
    scores = np.fromfile(q6_path, dtype='>i4').astype(np.int64)
    seen = np.zeros(8192, dtype=bool)
    seen[prompt] = True
    for i, (row, q, token, inp) in enumerate(zip(trace, scores.reshape(-1,8192), tokens,
                                                  [prompt[-1], *tokens[:-1]], strict=True)):
        rank = q if mode else q*np.where(seen, np.where(q>0,100,169),130)
        if (int(row[0]), int(row[1]), int(rank.argmax())) != (i, inp, token):
            raise ValueError('native trace disagrees with independent signed-Q6 ranking')
        seen[token] = True
    return tokens


def main(a):
    export = a.export
    manifest = pinned_json(export/'manifest.json', EXPORT_SHA)
    if (manifest['checkpoint_sha256'], manifest['tokenizer_sha256'], manifest['context']) != (
            CHECKPOINT_SHA, TOKENIZER_SHA, 256):
        raise ValueError('wrong retained export')
    for name, record in manifest['files'].items():
        if Path(name).name != name:
            raise ValueError('invalid manifest name')
        identity(export/name, record['bytes'], record['sha256'])
    for path, sha in [(a.tokenizer,TOKENIZER_SHA), (a.archived,OLD_ANSWERS_SHA),
                      (a.fixed,FIXED_SHA), (GATE,GATE_SHA)]:
        pinned(path,sha)
    old = jsonl(a.archived)
    validate_panel(jsonl(GATE),jsonl(a.fixed),old)
    prior = pinned_json(a.source_receipt,a.source_sha)
    before = {str(p.relative_to(a.stage/'source')):file_sha(p)
              for p in sorted((a.stage/'source').rglob('*')) if p.is_file()}
    if before != prior['source_hashes']:
        raise ValueError('staged oracle source inventory does not match earlier native replay')
    a.out.mkdir()
    if build(a.stage,a.out,configure_host) != before:
        raise ValueError('native source drift during build')
    tok=load_tokenizer(a.tokenizer)
    def replay(job):
        i, mode = job
        r=old[i]
        prompt=[BOS,USER,*text_ids(tok,r['question']),EOT,ASSISTANT]
        cap=r['cap']
        if len(prompt)+cap-1>256:
            raise ValueError('prompt would exhaust native context')
        arm = 'greedy' if mode else 't75'
        out = a.out/f'{i:03d}-{arm}'
        out.mkdir()
        wire=out/'prompt.bin'
        wire.write_bytes(struct.pack(f'>8sIII{len(prompt)}H', b'T64PRM02', len(prompt),cap,mode,*prompt))
        q6=out/'logits.q6'
        run=subprocess.run([a.out/'replay',export/'x5_resident.bin',wire,export/'engram_kv_fused.bin',
                            export/'engram_norms.bin',export/'sol11_bank.bin','legacy',q6],
                           env={**os.environ,'T64_G3_ASSETS':str(export)}, text=True, capture_output=True,check=True)
        if run.stderr != 'packed_calls=0\n':
            raise ValueError('unexpected non-INT4 dispatch')
        trace=out/'trace.txt'
        trace.write_text(run.stdout)
        ids=validate_trace(run.stdout,q6,prompt,cap,mode)
        decoded=tok.decode([i for i in ids if i not in (EOS,EOT)],skip_special_tokens=True).strip()
        stop=stop_for(ids)
        return dict(index=i,id=r['id'],set=r['set'],mode=arm,n_tokens=len(ids),
                    stop=stop,cap=cap,prompt_tokens=len(prompt),archived_stop=r['stop'],
                    archive_observables_equal=(stop,len(ids),decoded)==(r['stop'],r['n_tokens'],r['answer']),
                    prompt_sha256=file_sha(wire),trace_sha256=file_sha(trace),q6_sha256=file_sha(q6))
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        rows=list(pool.map(replay,[(i,m) for i in range(a.items) for m in (0,1)]))
    summary={mode:dict(stops=dict(Counter(r['stop'] for r in rows if r['mode']==mode)),
                       archived_exact_observables=sum(r['archive_observables_equal'] for r in rows if r['mode']==mode))
             for mode in ('t75','greedy')}
    receipt=dict(schema='tensor64.d640-int4-host-panel.v1',summary=summary,rows=rows,
                 source_receipt_sha256=a.source_sha,native_sha256=file_sha(a.out/'replay'),
                 configured_host_sha256=file_sha(a.out/'source'/CORE/'host_engram_replay.c'),
                 checkpoint_sha256=CHECKPOINT_SHA,export_sha256=EXPORT_SHA,tokenizer_sha256=TOKENIZER_SHA,
                 archived_answers_sha256=OLD_ANSWERS_SHA, fixed95_sha256=FIXED_SHA,gate_sha256=GATE_SHA)
    (a.out/'receipt.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    print(json.dumps(summary,sort_keys=True))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for arg in ('export','tokenizer','archived','fixed','stage','source_receipt','out'):
        cli.add_argument(arg,type=lambda p:Path(p).resolve())
    cli.add_argument('source_sha')
    cli.add_argument('--items',type=int,choices=range(1,96),default=95)
    cli.add_argument('--workers',type=int,choices=range(1,5),default=2)
    main(cli.parse_args())
