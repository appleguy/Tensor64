"""Run the TBMA host tile model on saved Broad64 IDs. No RSP timing or parity claim."""
import argparse
import json
from pathlib import Path
import subprocess

import host_projection as hp
from host_projection import build
import v8_decode as dec
from v8_four_rank import divergence

WORK = '/mnt/d/t64/broad-projection-host-20261228'
DRIVER = r"""
    int prompt[128], p=argc-1;
    assert(0<p && p<128);
    for (int i=0;i<p;++i) prompt[i]=atoi(argv[i+1]);
    int token=tb_prompt_step(prompt,p);
    unsigned n=0;
    for (;;) {
        if (token<0) { fprintf(stderr,"failed: %s\n",tb_error()); return 1; }
        assert(position==p+n);
        ++n;
        fprintf(stderr,"%d ",token);
        if (TB_IS_STOP(token) || position+1>=TB_CONTEXT) break;
        token=tb_step(token);
    }
    assert(!v8_staged_unbind(true));
    fclose(image);
    assert(measured.head_done==n && measured.scans==39*n && measured.heads==308*n);
    assert(measured.attn_jobs==360*p+24+384*(n-1));
    assert(measured.down_jobs==(11*p+1+12*(n-1))*48);
    return 0;
}
"""


def units(adapt=hp.all_variant):
    hp.configure('all')
    harness = (build.HERE/'host_projection.inc').read_text().split('#ifdef CHECK_BOUNDARY')[0]
    harness = harness.replace('int main(void)', '#include <stdlib.h>\nint main(int argc,char **argv)')
    paths = [build.CORE/(s+'.c') for s in
             ('tinybrain','v8_live_bind','v8_executor','v8x_trace','v8_staged_file','vocab')]
    for unit in paths+[build.N64/'tinybrain_packed_kernels/packed_kernels.c']:
        src = build.source(unit)
        if unit.name == 'tinybrain.c':
            src = (adapt(unit, src) + '\n' + build.source(build.CORE/'v8_staged_file.h')
                   + build.EXTRA['linked.inc'] + '\n' + harness + DRIVER)
        elif unit.name == 'packed_kernels.c':
            src = adapt(unit, src) + hp.model()
        yield unit.stem+'.o', src


def evaluate(prompts, out, *, trace_hook=None, adapt=hp.all_variant, extra_flags=(), work_root=WORK):
    flags = '-std=c11 -O2 -fno-fast-math -ffp-contract=off -DTB_V8 -DTB_CONTEXT=128 ' \
            '-DTB_PACKED_GATE -DTB_PACKED_EXECUTOR -DTB_PK_HOST_TEST -DTB_PK_ENABLE_Q8 -DALL_ROLES'
    # Keep the original sector protocol and two in-place images. Each prompt
    # starts a fresh decoder process with its own buffers and KV.
    header, body = hp.reader().split('with subprocess.Popen',1)
    # Trace records share stdout with sector requests. Drain both immediately
    # so a large prefill cannot fill a separate undrained pipe.
    if trace_hook:
        body = body.replace("        off,n=map(int,line.split())", """        if line.startswith(b'@'):
            trace.append(list(map(int,line[1:].split())))
            continue
        off,n=map(int,line.split())""")
    code = header + """
import json, concurrent.futures
def run_one(item):
    key, ids = item
    trace = []
    with subprocess.Popen(['./panel',*map(str,ids)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE) as run:
""" + '\n'.join('    '+line for line in body.splitlines()[1:-1]) + """
        result=run.stderr.read()
        if run.wait(): raise RuntimeError((key,result))
        row = key,list(map(int,result.split()))
        return (*row,trace) if trace else row
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    for result in pool.map(run_one, """ + repr(list(prompts.items())) + """):
        print(json.dumps(result),flush=True)
"""
    compile(code, '<panel>', 'exec')
    objs = []
    work = work_root + ('-routes' if trace_hook else '')
    hp.flux('mkdir',work,directory='/mnt/d/t64')
    try:
        for obj, src in units(adapt):
            if trace_hook and obj == 'tinybrain.o':
                src = trace_hook(src)
            objs.append(obj)
            hp.flux('env','TMPDIR='+work,'gcc',*flags.split(),*extra_flags,'-pipe','-x','c','-c','-','-o',obj,
                    data=src,directory=work)
        hp.flux('env','TMPDIR='+work,'gcc',*objs,'-lm','-o','panel',directory=work)
        return subprocess.run(['fleet-ssh','-C',work,'flux','nice','-n','10','env',
                        'PYTHONPATH=/home/tech/llama.cpp/gguf-py',hp.PY,'-B','-'],
                       input=code,text=True,stdout=out,check=True).stdout
    finally:
        hp.flux('rm','-f','--','panel',*objs,directory=work)
        hp.flux('rmdir',work,directory='/mnt/d/t64')


def read(path, prompts):
    results = {}
    for line in path.read_text().splitlines():
        key, ids = json.loads(line)
        room = 128-len(prompts[key])
        if (key in results or not 0<len(ids)<=room or any(not 0<=i<32000 for i in ids)
                or set(ids[:-1]) & {1,7} or (len(ids)<room and ids[-1] not in {1,7})):
            raise ValueError(key)
        results[key] = ids
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('control',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    prompts,_ = dec.controls(args.control)
    args.output.mkdir(exist_ok=True)
    raw = args.output/'predictions.jsonl'
    prior = read(raw,prompts) if raw.exists() else {}
    todo = {k:prompts[k] for k in sorted(prompts,key=lambda k:k!='b18') if k not in prior}
    if todo:
        with raw.open('a') as out:
            evaluate(todo,out)
    results = read(raw,prompts)
    if results.keys()!=prompts.keys():
        raise ValueError('incomplete panel')
    parts = dec.vocabulary({i for ids in results.values() for i in ids})
    text = dec.render(prompts,{k:[v] for k,v in results.items()},4,parts)
    archived = args.control/'value/a12/value.tsv'
    if text.encode() != archived.read_bytes():
        raise ValueError('Packed output changed. Review the new predictions separately from A12.')
    native = dec.panel((args.control/'native.tsv').read_text(),
                       json.loads((args.control/'native-lengths.json').read_bytes())['v6'])
    changes = divergence({k[1:]:list(row[1]) for k,row in native.items()},results)
    (args.output/'changes.json').write_text(json.dumps(changes,indent=2)+'\n')
    print(len(results),'b18',results['b18'])


if __name__=='__main__':
    main()

# Tensor64 Training Lead · Codex GPT-6 · 01a2ac1e-73f2-7923-acfc-75a2f169345a · trial-dlq.12.53.3
