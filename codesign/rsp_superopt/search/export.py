"""Export default-off assembler patches and link-check whole overlays privately."""
import argparse
import difflib
import json
import struct
import subprocess
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from codesign.rsp_superopt.verify.target import SOURCE, incumbent
from codesign.rsp_superopt.search.search import expanded_target


def text_section(path):
    data = Path(path).read_bytes()
    if data[:6] != bytes.fromhex('7f454c460102'):
        raise ValueError('not ELF32 big-endian')
    off = struct.unpack_from('>I',data,32)[0]
    ent,n,idx = struct.unpack_from('>HHH',data,46)
    sections = [struct.unpack_from('>10I',data,off+ent*j) for j in range(n)]
    ns = sections[idx]
    names = data[ns[4]:ns[4]+ns[5]]
    for sec in sections:
        if names[sec[0]:].split(b'\0')[0] == b'.text':
            return data[sec[4]:sec[4]+sec[5]]
    raise ValueError('missing text section')


def replace_body(src, body):
    start = src.index('.Lbatch_inner_block:')+len('.Lbatch_inner_block:')
    end = src.index('\n move t0, s3',start)
    return src[:start]+'\n'+body+'\n'+src[end:]


def word_body(row):
    return '\n'.join(f' .word 0x{w:08x} /* {s} */' for w,s in zip(row['words'],row['assembly']))


def assemble(src, name, out, toolchain, define=None):
    source = out/(name+'.S')
    source.write_text(src)
    elf = out/(name+'.elf')
    cmd = [str(toolchain/'bin/mips64-elf-gcc'),'-march=mips1','-mabi=32','-Wa,--fatal-warnings',
           '-I'+str(toolchain/'mips64-elf/include'),'-L'+str(toolchain/'mips64-elf/lib'),
           '-nostartfiles','-Wl,-Trsp.ld','-Wl,--gc-sections','-o',str(elf),str(source)]
    if define is not None:
        cmd.insert(1,f'-DT64_RSP_SUPEROPT={define}')
    run = subprocess.run(cmd,capture_output=True,text=True)
    (out/(name+'.stdout')).write_text(run.stdout)
    (out/(name+'.stderr')).write_text(run.stderr)
    result = {'exit_code':run.returncode,'argv':cmd,'elf':str(elf)}
    if run.returncode == 0:
        result['imem_bytes'] = len(text_section(elf))
    else:
        result['error'] = run.stderr[-1800:]
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--search',action='append',required=True)
    ap.add_argument('--outdir',required=True)
    ap.add_argument('--winners',required=True)
    ap.add_argument('--toolchain',default='/Users/tech/.local/share/n64-toolchain')
    a = ap.parse_args()
    out = Path(a.outdir).resolve(); out.mkdir(parents=True,exist_ok=True)
    dest = Path(a.winners).resolve(); dest.mkdir(parents=True,exist_ok=True)
    src = SOURCE.read_text()
    builds = {'baseline':assemble(src,'baseline',out,Path(a.toolchain))}
    for u in (2,4):
        t = expanded_target(incumbent(),u)
        builds[f'unroll{u}'] = assemble(replace_body(src,word_body({'words':t.words,'assembly':t.assembly})),f'unroll{u}',out,Path(a.toolchain))
    rows = []
    for path in a.search:
        report = json.loads(Path(path).read_text())
        for row in report['winners']:
            row.update(search_path=path,unroll=report['unroll'])
            if builds['baseline' if row['unroll']==1 else f'unroll{row["unroll"]}']['exit_code']==0:
                rows.append(row)
    rows.sort(key=lambda r:(r['ares']['cycles'],r['corrected']['cycles'],r['unroll'],r['candidate']))
    selected, seen = [],set()
    for row in rows:
        if row['sha256'] in seen:
            continue
        seen.add(row['sha256'])
        rank = len(selected)+1
        row['winner'] = f'w{rank}'
        row['rank'] = rank
        body = word_body(row)
        start = src.index('.Lbatch_inner_block:')+len('.Lbatch_inner_block:')
        end = src.index('\n move t0, s3',start)
        original = src[start:end]
        replacement = f'#if T64_RSP_SUPEROPT == {rank}\n{body}\n#else\n{original}\n#endif'
        patched = replace_body(src,replacement)
        patch = ''.join(difflib.unified_diff(src.splitlines(True),patched.splitlines(True),
                          fromfile='a/benchmarks/n64/kernels/rsp_scaled_i4.S',tofile='b/benchmarks/n64/kernels/rsp_scaled_i4.S'))
        # Git accepts empty context lines without a trailing prefix space.
        patch = patch.replace('\n \n','\n\n')
        (dest/f'w{rank}.patch').write_text(patch)
        (dest/f'w{rank}.inc').write_text(body+'\n')
        build = assemble(patched,f'w{rank}',out,Path(a.toolchain),rank)
        if build['exit_code']:
            raise RuntimeError('winner overlay failed assembly')
        expected = b''.join(w.to_bytes(4,'big') for w in row['words'])
        text = text_section(out/f'w{rank}.elf')
        if text.count(expected)!=1:
            raise RuntimeError('final ELF does not contain exact candidate words once')
        row['overlay_imem_bytes'] = build['imem_bytes']
        row['elf_exact_word_match'] = True
        (dest/f'w{rank}.json').write_text(json.dumps(row,indent=2)+'\n')
        builds[f'w{rank}'] = build
        disabled = assemble(patched,f'w{rank}-off',out,Path(a.toolchain),0)
        if disabled['exit_code'] or text_section(out/f'w{rank}-off.elf')!=text_section(out/'baseline.elf'):
            raise RuntimeError('default-off patch changes baseline text')
        builds[f'w{rank}-off'] = disabled
        selected.append(row)
        if len(selected)==5:
            break
    summary = {'schema':'rsp-search-export/v1','builds':builds,'winners':selected}
    (out/'export.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({'builds':{k:{x:v[x] for x in ('exit_code','imem_bytes','error') if x in v} for k,v in builds.items()},
                      'winners':[{k:r[k] for k in ('winner','unroll','overlay_imem_bytes')} for r in selected]}))


if __name__ == '__main__':
    main()
