"""Validate complete paired-command counter captures against the Ares oracle run."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROM = HERE / 'g3_group_counter_probe.z64'
CAPTURES = Path('/Volumes/NVM/Tensor64-Private/working/g3_group_counter_probe/t64-probe-console-20261111-command-pair')
SIZES = (1, 2, 8, 9, 16)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def parse(path):
    raw = path.read_bytes()
    lines = raw.decode().splitlines()
    digest = sha(ROM.read_bytes())
    if lines.count('ROM_SHA256=' + digest) != 1 or lines.count('T64COUNT,DONE,ok=1') != 1 or any('T64BENCH,CRASH,' in s for s in lines):
        raise ValueError('bad ROM digest or incomplete capture')
    rows = []
    for line in lines:
        if not line.startswith('T64COUNT,SAMPLE,'):
            continue
        d = dict(item.split('=', 1) for item in line.split(',')[2:])
        fixture, groups, observed, errors = (int(d[k]) for k in ('fixture', 'groups', 'observed', 'errors'))
        if observed != groups or errors or len(d['crc']) != 8:
            raise ValueError('group count or arithmetic oracle failure')
        previous_groups = 2 if groups == 1 else 1
        if int(d['previous_groups']) != previous_groups or int(d['previous']) != previous_groups or len(d['previous_crc']) != 8:
            raise ValueError('previous command count failure')
        rows.append((fixture, groups, d['crc'], d['previous_crc']))
    if [(f, g) for f, g, _, _ in rows] != [(f, g) for f in range(4) for g in SIZES]:
        raise ValueError('sample order or coverage mismatch')
    return rows, sha(raw)

def main():
    expected, ares_sha = parse(HERE / 'ares_run.log')
    captures = [parse(CAPTURES / f'guest-{i}.log') for i in range(2)]
    if any(rows != expected for rows, _ in captures):
        raise ValueError('physical CRCs differ from Ares oracle')
    print(json.dumps({'schema':'tensor64-g3-group-counter-command-pair-v1',
        'evidence':'PHYSICAL-CONSOLE-CAPTURE', 'rom_sha256':sha(ROM.read_bytes()),
        'overlay_sha256':sha((HERE/'rsp_scaled_i4.S').read_bytes()),
        'ares_log_sha256':ares_sha, 'physical_log_sha256':[h for _,h in captures],
        'capture_path':str(CAPTURES), 'groups':list(SIZES), 'fixtures':4,
        'physical_runs':2, 'samples_per_run':len(expected),
        'scope':'Two consecutive 32-row paired GEMV commands with repeated inputs; exercises full overlay DMA and cached/wide activation paths. Not a real G3 schedule or per-matrix trace.'}, indent=2, sort_keys=True))

if __name__ == '__main__':
    main()
