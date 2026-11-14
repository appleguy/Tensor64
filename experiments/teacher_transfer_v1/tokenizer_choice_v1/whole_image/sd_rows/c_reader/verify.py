#!/usr/bin/env python3
"""Host/native tests and private-byte provenance guard; no device access."""
import hashlib, json, os, pathlib, subprocess, tempfile
P = pathlib.Path(__file__).resolve().parent
S = P.parent
W = S.parent
TMP = pathlib.Path('/Volumes/NVM/AI_Agent_Runtime/tmp')
ROM = pathlib.Path('/Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/build-phys/g5l2/x5v6_g5l2.z64')
PACKED = pathlib.Path('/Volumes/NVM/Tensor64-Private/working/t64-sd-rows/rows-16k.sectors')

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def run(*args): subprocess.run(args,check=True)
def main():
    pin=json.loads((W/'pinned_16k.json').read_text()); receipt=json.loads((S/'manifest.json').read_text())
    row=next(s for s in pin['sections'] if s['id']=='g3_rows.bin')
    if digest(ROM)!=pin['rom_sha256'] or digest(PACKED)!=receipt['packed_sha256'] or PACKED.stat().st_size!=receipt['packed_bytes']:
        raise ValueError('private artifact SHA/size mismatch')
    with ROM.open('rb') as f:
        f.seek(row['offset']); raw=f.read(row['size'])
    if len(raw)!=row['size'] or hashlib.sha256(raw).hexdigest()!=row['sha256'] or row['sha256']!=receipt['input_sha256'] or row['size']!=16384*272:
        raise ValueError('pinned ROM extent mismatch')
    cc=os.environ.get('CC','clang')
    flags=['-std=c99','-O2','-mcpu=apple-m2','-Wall','-Wextra','-Werror','-pedantic','-fsanitize=address,undefined','-fno-omit-frame-pointer']
    with tempfile.TemporaryDirectory(prefix='t64-sd-c-',dir=TMP) as tmp:
        for name in ('test_reader','crosscheck'):
            exe=str(pathlib.Path(tmp)/name)
            run(cc,*flags,str(P/'row_reader.c'),str(P/(name+'.c')),'-o',exe)
            if name=='test_reader': run(exe)
            else: run(exe,str(ROM),str(PACKED),str(row['offset']))
    print(json.dumps({'rom_sha256':pin['rom_sha256'],'row_sha256':row['sha256'],'packed_sha256':receipt['packed_sha256'],'checked_rows':16384,'evidence':'host C + SHA guard, not console'},indent=2))
if __name__=='__main__': main()
