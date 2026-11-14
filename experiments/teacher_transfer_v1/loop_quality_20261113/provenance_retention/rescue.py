#!/usr/bin/env python3
"""One bounded scan: link finalized queue artifacts without altering the producer."""
import hashlib, json, os, pathlib, shutil, sys

ROOT=pathlib.Path('/srv/wrx-windows/T/Tensor64/b-vi34-sqresume')
DEST=pathlib.Path('/srv/wrx-windows/T/Tensor64/quality-queue-preservation-v1')
E=pathlib.Path('/srv/wrx-windows/E/Tensor64/b-vi34-sft')
TOK=pathlib.Path('/srv/wrx-windows/E/Tensor64/g2b-prod-frozen')
FLOOR=40_000_000_000
ITEMS=('sqce17','sqmix17','sqce18','sqmix18')

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()

def link(source,target):
    if source.is_symlink() or not source.is_file(): raise ValueError('unsafe or missing source '+str(source))
    target.parent.mkdir(parents=True,exist_ok=True)
    try:
        os.link(source,target,follow_symlinks=False)
        return
    except FileExistsError:
        if os.path.samefile(source,target): return
    except OSError as e:
        if e.errno not in (1,18,95): raise
    # Exclusive initial copy or resume only an exact verified prefix, without overwriting.
    size=source.stat().st_size
    if shutil.disk_usage(DEST.parent).free < FLOOR+size+1_000_000_000:
        raise ValueError('space floor before copy '+str(source))
    try: dst=target.open('xb')
    except FileExistsError:
        if target.is_symlink() or not target.is_file() or target.stat().st_size>size:
            raise ValueError('existing destination conflict '+str(target))
        dst=target.open('rb+')
    with source.open('rb') as src, dst:
        before=os.fstat(src.fileno()); remaining=os.fstat(dst.fileno()).st_size
        while remaining:
            k=min(remaining,16*1024*1024)
            if src.read(k)!=dst.read(k): raise ValueError('existing destination conflict '+str(target))
            remaining-=k
        dst.seek(0,os.SEEK_END)
        while True:
            if shutil.disk_usage(DEST.parent).free < FLOOR+1_000_000_000:
                raise ValueError('space floor during copy '+str(source))
            chunk=src.read(16*1024*1024)
            if not chunk: break
            dst.write(chunk)
        dst.flush(); os.fsync(dst.fileno()); after=os.fstat(src.fileno())
    if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
        raise ValueError('source changed during copy '+str(source))

def verify_receipt(dest, full=False):
    p=dest/'receipt.json'; data=json.loads(p.read_text()); files=data['files']
    if data.get('schema')!='queue-retained-v1' or data.get('item') not in ITEMS:
        raise ValueError('invalid receipt schema or item')
    if not isinstance(files,dict) or not files: raise ValueError('empty inventory')
    for name,meta in files.items():
        rel=pathlib.PurePosixPath(name)
        if rel.is_absolute() or '..' in rel.parts: raise ValueError('unsafe receipt path')
        f=dest/name
        if f.is_symlink() or not f.is_file() or f.stat().st_size!=meta['bytes']:
            raise ValueError('receipt file missing or size mismatch '+name)
        if full and digest(f)!=meta['sha256']: raise ValueError('receipt digest mismatch '+name)
    manifest=dest/'export/manifest.json'
    if digest(manifest)!=data['source_export_manifest_sha256'] or digest(manifest)!=files['export/manifest.json']['sha256']:
        raise ValueError('receipt manifest digest mismatch')
    m=json.loads(manifest.read_text()); expected=data['checkpoint_sha256']
    if (m.get('checkpoint_sha256')!=expected or files['final.pt']['sha256']!=expected or
        (dest/'final.sha').read_text().strip()!=expected): raise ValueError('receipt checkpoint binding mismatch')
    for field,name in (('architecture_sha256','architecture.json'),('tokenizer_sha256','tokenizer.json')):
        if m[field]!=files[name]['sha256'] or digest(dest/name)!=m[field]: raise ValueError('receipt config mismatch')
    for name,meta in m['files'].items():
        if files['export/'+name]!=meta: raise ValueError('receipt component binding mismatch '+name)
    return data

def rescue(item):
    found=list(DEST.glob(item+'-*/receipt.json'))
    if len(found)>1: raise ValueError('multiple receipts '+item)
    if found:
        data=verify_receipt(found[0].parent,full=True)
        return 'ALREADY '+item+' '+data['checkpoint_sha256']
    ck=ROOT/('out-'+item)/'final.pt'; sh=ck.with_name('final.sha'); export=ROOT/('exp-'+item)
    man=export/'manifest.json'; panel=ROOT/'seeds'/('panel-'+item+'t75')/'summary.json'
    if not (ck.is_file() and sh.is_file() and man.is_file() and panel.is_file()): return 'NOT_READY '+item
    expected=sh.read_text().strip()
    if len(expected)!=64 or any(c not in '0123456789abcdef' for c in expected): raise ValueError('bad final.sha '+item)
    m=json.loads(man.read_bytes())
    panel_sha=digest(panel)
    runitem_sha=digest(ROOT/'seeds/quality-queue-15-18/runitem.sh')
    worker_sha=digest(ROOT/'seeds/quality-queue-15-18/worker.sh')
    training_log=ROOT/('out-'+item)/'sft_log.jsonl'
    with training_log.open() as f: training_meta=json.loads(f.readline())['meta']
    training_log_sha=digest(training_log)
    trainer_sha=digest(E/'code/experiments/g2b_sft_design/sft_open.py')
    exporter_sha=digest(E/'code/experiments/g2b_sft_design/export_g3_checkpoint.py')
    if m.get('schema')!='t64-g3-export-v1' or m.get('checkpoint_sha256')!=expected: raise ValueError('bad manifest binding '+item)
    # A finished panel summary additionally demonstrates export command has returned;
    # manifest alone is written before the exporter's validator finishes.
    if shutil.disk_usage(DEST.parent).free < FLOOR+1_000_000_000: raise ValueError('space floor '+item)
    dest=DEST/(item+'-'+expected[:12]); dest.mkdir(parents=True,exist_ok=True)
    receipt=dest/'receipt.json'
    if receipt.is_file():
        data=json.loads(receipt.read_text())
        if data.get('checkpoint_sha256')!=expected: raise ValueError('receipt conflict '+item)
        return 'ALREADY '+item+' '+expected
    # Link the checkpoint first so producer unlink cannot erase its data.
    link(ck,dest/'final.pt'); link(sh,dest/'final.sha')
    link(man,dest/'export'/'manifest.json')
    for p in sorted(export.rglob('*')):
        if p.is_symlink(): raise ValueError('symlink in export')
        if p.is_file() and p!=man: link(p,dest/'export'/p.relative_to(export))
    # E is a different filesystem: copy tiny configs exclusively, never overwrite.
    for name in ('tokenizer.json','architecture.json'):
        source=TOK/name; target=dest/name; raw=source.read_bytes()
        if not target.exists():
            with target.open('xb') as f: f.write(raw)
        if target.read_bytes()!=raw: raise ValueError('config mismatch '+name)
    files={}
    for p in sorted(dest.rglob('*')):
        if p.is_file() and p!=receipt and not p.name.startswith('.receipt-'):
            a=p.stat(); h=digest(p); b=p.stat()
            if (a.st_size,a.st_mtime_ns)!=(b.st_size,b.st_mtime_ns): raise ValueError('file changed '+str(p))
            files[str(p.relative_to(dest))]={'bytes':b.st_size,'sha256':h}
    if files['final.pt']['sha256']!=expected: raise ValueError('checkpoint digest mismatch '+item)
    for name,meta in m['files'].items():
        got=files['export/'+name]
        if got['sha256']!=meta['sha256'] or got['bytes']!=meta['bytes']: raise ValueError('export digest mismatch '+name)
    for field,name in (('architecture_sha256','architecture.json'),('tokenizer_sha256','tokenizer.json')):
        if files[name]['sha256']!=m[field]: raise ValueError('config digest mismatch '+name)
    meta={'schema':'queue-retained-v1','item':item,'checkpoint_sha256':expected,'source_final_sha256':files['final.sha']['sha256'],'source_export_manifest_sha256':files['export/manifest.json']['sha256'],'source_panel_summary_sha256':panel_sha,'runitem_sha256':runitem_sha,'worker_sha256':worker_sha,'training_log_sha256':training_log_sha,'training_meta':training_meta,'trainer_sha256':trainer_sha,'exporter_sha256':exporter_sha,'input_sha256':digest(E/'sq-ce.jsonl' if item.startswith('sqce') else ROOT/'sq-mix.jsonl'),'replay_sha256':digest(E/'s4_replay3k.jsonl'),'files':files,'note':'hardlinks or exclusive verified copies; hardlinked files are not immutable'}
    payload=(json.dumps(meta,indent=2,sort_keys=True)+'\n').encode()
    temp=dest/('.receipt-'+str(os.getpid())+'.tmp')
    with temp.open('xb') as f:
        f.write(payload); f.flush(); os.fsync(f.fileno())
    if receipt.exists(): raise ValueError('receipt already exists')
    os.rename(temp,receipt)  # single claimed writer; published only after fsync
    verify_receipt(dest)
    return 'PRESERVED '+item+' '+expected+' '+str(dest)

def main():
    DEST.mkdir(exist_ok=True)
    items=sys.argv[1:] or ITEMS
    if any(item not in ITEMS for item in items): raise SystemExit('invalid item')
    failures=0
    for item in items:
        try: print(rescue(item),flush=True)
        except Exception as e:
            failures+=1; print('ERROR '+item+' '+type(e).__name__+' '+str(e),flush=True)
    if failures: raise SystemExit(1)
if __name__=='__main__': main()
