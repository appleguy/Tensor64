#!/usr/bin/env python3
"""Reverify the bank, run one SC64 sustained trial and compare its CRC SRAM to the CPU oracle."""
import argparse
import contextlib
import hashlib
import json
import os
import re
import select
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from sc64_lock import sc64_session, require_rom_status
from t64_screens import collect_screens, write_screens
from run_sd_tail_probe_physical import discover_ports, stop_debug_process
from run_e2e_decoder_v1_physical import wait_for_guest_save
from scripts.verify_grouped_stream_physical import read_crc_checked_payload
import sc64_live as live
from configure_sol11 import validate_extents

DEPLOYER = ROOT / 'dist/summercart64_payload/host-tools/sc64deployer'
EXPECTED_SHA = '37fdd615459f581a40d005395e6fa5351a50acf6f67e79b0b55a8f74a5f52cb7'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''): h.update(block)
    return h.hexdigest()


def compare_tokens(lines, expected):
    if len(lines) != 128 or len(expected) != 128:
        raise ValueError('exactly 128 guest and host records required')
    rows=[]; mismatches=[]
    for i,(line,host) in enumerate(zip(lines,expected)):
        row=dict(x.split('=',1) for x in line.split(',')[2:])
        if int(row['index'])!=i or int(row['input'])!=int(host[1]) or int(row['id'])!=int(host[2]) or row['crc'].lower()!=host[3].lower():
            mismatches.append({'index':i,'guest':row,'host':host})
        rows.append(row)
    return rows, mismatches


def parse_stall_capture(log):
    """Reject missing, truncated or overflowing P4 edge captures."""
    def records(kind):
        prefix = 'T64EDGE,' + kind + ','
        out = []
        for line in log.splitlines():
            if not line.startswith(prefix):
                continue
            pairs = [item.split('=', 1) for item in line[len(prefix):].split(',')]
            row = dict(pairs)
            if len(row) != len(pairs):
                raise ValueError('duplicate stall field')
            out.append({k: int(v) for k, v in row.items()})
        return out
    chains, meta, events = records('CHAIN'), records('STALL_META'), records('STALL_EVENT')
    chain_fields = {'index', 'isr_issued', 'poll_issued', 'isr_completed', 'poll_completed', 'isr_stale', 'max_in_flight'}
    if len(chains) != 128 or any(set(r) != chain_fields or r['index'] != i or
                                 any(v < 0 for v in r.values()) or r['max_in_flight'] > 1
                                 for i, r in enumerate(chains)):
        raise ValueError('incomplete or invalid P4 chain counters')
    if len(meta) != 3 or any(set(r) != {'index', 'main', 'irq', 'lost_main', 'lost_irq'} or
                             r['index'] != i or r['main'] < 0 or r['irq'] < 0 or
                             r['lost_main'] != 0 or r['lost_irq'] != 0
                             for i, r in enumerate(meta)):
        raise ValueError('incomplete or overflowing P4 edge buffers')
    allowed = {1, 2, 10, 11, 65, 66, 67, 68}
    grouped = [[] for _ in range(3)]
    for row in events:
        if (set(row) != {'index', 'tick', 'event', 'id', 'detail', 'irq'} or
            row['index'] not in range(3) or row['event'] not in allowed or row['irq'] not in (0, 1) or
            not 0 <= row['tick'] <= 0xffffffff or not 0 <= row['id'] <= 0xffff or not 0 <= row['detail'] <= 0xff):
            raise ValueError('invalid P4 event')
        grouped[row['index']].append(row)
    for i, rows in enumerate(grouped):
        if (sum(r['irq'] == 0 for r in rows) != meta[i]['main'] or
            sum(r['irq'] == 1 for r in rows) != meta[i]['irq'] or
            not allowed.issubset({r['event'] for r in rows})):
            raise ValueError(f'incomplete P4 events for token {i}')
    return {'chains': chains, 'buffers': meta, 'events': grouped}


def parse_t75_summary(payload, required):
    rows=[line for line in payload.splitlines() if line.startswith('T64BENCH,G3_T75_SUMMARY,')]
    if not rows and not required:
        return None
    if len(rows)!=1:
        raise ValueError('expected exactly one T75 timing summary')
    try:
        pairs=[x.split('=',1) for x in rows[0].split(',')[2:]]
        data=dict(pairs)
        if len(pairs)!=len(data) or set(data)!={'count','total_ticks','min_ticks','max_ticks','ticks_per_sec'}:
            raise ValueError('T75 timing fields')
        values={k:int(v) for k,v in data.items()}
    except (TypeError, ValueError) as exc:
        raise ValueError('invalid T75 timing summary') from exc
    n,total,lo,hi,hz=(values[k] for k in ('count','total_ticks','min_ticks','max_ticks','ticks_per_sec'))
    if n!=128 or hz<=0 or lo<0 or hi<lo or not lo*n<=total<=hi*n:
        raise ValueError('inconsistent T75 timing summary')
    return values


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--build', type=Path, required=True)
    ap.add_argument('--verify-rom', type=Path, required=True)
    ap.add_argument('--bank', type=Path, required=True)
    ap.add_argument('--expected', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--bank-sha256', default=EXPECTED_SHA, help='full expected bank SHA-256 (legacy synthetic bank by default)')
    ap.add_argument('--verify-timeout', type=int, default=300, help='seconds for full SD SHA verification')
    ap.add_argument('--hold-timeout', type=int, default=1200, help='SC64 lease timeout, including verification and decode')
    ap.add_argument('--wait-timeout', type=int, default=60, help='seconds to queue for the SC64 lease')
    ap.add_argument('--park-readback', type=Path, help='require a matching park ROM readback at this new path')
    ap.add_argument('--dry-run', action='store_true', help='host-side preflight only: validate build, bank, extents and expected output, then stop')
    ap.add_argument('--edge-timer', choices=('off','on'), help='SRAM boot control for an edge-trace ROM')
    ap.add_argument('--edge-capture', choices=('off','on'), default='on', help='gate edge observations in an edge-trace ROM')
    a = ap.parse_args()
    if not a.dry_run:
        ap.error('legacy G3 sustained requires 256 positions and is PC-only. '
                 'Physical console models require 128 total positions. '
                 'Use --dry-run for offline preflight.')
    build, out = a.build.resolve(), a.output.resolve()
    meta = json.loads((build/'manifest.json').read_text())
    synthetic = meta.get('g3_runtime', {}).get('synthetic', True)
    if meta.get('g3_runtime', {}).get('stall_probe') and (a.edge_timer is None or a.edge_capture != 'on'):
        raise ValueError('P4 stall probe requires --edge-timer off or on and --edge-capture on')
    expected_sha = a.bank_sha256.lower()
    if not re.fullmatch(r'[0-9a-f]{64}', expected_sha):
        raise ValueError('bank SHA must be 64 hexadecimal characters')
    if a.wait_timeout < 1 or a.verify_timeout < 1 or a.hold_timeout < a.verify_timeout + 900:
        raise ValueError('hold timeout must cover verification plus 900 seconds for decode and teardown')
    bank_size = a.bank.stat().st_size
    if not bank_size or bank_size % 512:
        raise ValueError('bank size must be a positive whole number of sectors')
    layout = meta['engram_layout']
    if layout.get('sectors_needed', bank_size // 512) != bank_size // 512:
        raise ValueError('build geometry and bank byte size differ')
    extents = validate_extents(layout['sector_extents'], bank_size // 512)
    rom, elf = build/meta['rom_file'], build/meta['elf_file']
    if sha(rom) != meta['rom_sha256'] or sha(elf) != meta['elf_sha256'] or sha(a.bank) != expected_sha:
        raise ValueError('build or source bank SHA mismatch')
    expected = [line.split() for line in a.expected.read_text().splitlines() if line.strip()]
    if len(expected)!=128 or any(len(x)!=9 or int(x[0])!=i for i,x in enumerate(expected)):
        raise ValueError('expected CPU replay must have 128 indexed records')
    if a.dry_run:
        if out.exists():
            raise ValueError(f'output {out} exists; the real run needs a fresh directory')
        print(json.dumps({'dry_run':True,'build':str(build),'rom_sha256':sha(rom),'rom_bytes':rom.stat().st_size,
                          'verify_rom':str(a.verify_rom.resolve()),'bank_bytes':bank_size,'bank_sha256':expected_sha,
                          'extents':extents,'expected':str(a.expected.resolve()),'output':str(out)},indent=2))
        return 0
    out.mkdir(parents=True, exist_ok=False)
    (out/'inputs.json').write_text(json.dumps({'rom_sha256':sha(rom),'elf_sha256':sha(elf),
        'verify_rom_sha256':sha(a.verify_rom),'bank_sha256':expected_sha, 'bank_bytes':bank_size, 'verify_timeout':a.verify_timeout,'expected_sha256':sha(a.expected),
        'extents':extents,'model_sha256':sha(build/'oracle/weights_full.bin'), 'synthetic':synthetic},indent=2)+'\n')
    live.guard()
    require_rom_status(a.verify_rom)
    require_rom_status(rom)
    with sc64_session('G3 sustained synthetic bank verification and generation',wait_timeout=a.wait_timeout,hold_timeout=a.hold_timeout,preflight_ping=True,teardown_reboot=True,
                      park_readback_path=a.park_readback, fail_closed_teardown=a.park_readback is not None) as session:
        ftdi, serial = discover_ports()
        verify = subprocess.run([str(DEPLOYER),'-p',ftdi,'upload','--reboot','--save-type','sram','--no-shadow',str(a.verify_rom)],capture_output=True,text=True,timeout=120)
        (out/'verify-upload.log').write_text(verify.stdout+verify.stderr)
        if verify.returncode: raise RuntimeError('verification ROM upload failed')
        session.record_rom(a.verify_rom)
        proc = subprocess.Popen([str(DEPLOYER),'-p',serial,'debug','--no-writeback'],cwd=out,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,bufsize=0)
        try:
            data=b''; deadline=time.monotonic()+a.verify_timeout
            while time.monotonic()<deadline and b'T64BENCH,G3_SD_FILE_DONE,' not in data:
                r,_,_=select.select([proc.stdout.fileno()],[],[],.25)
                if r: data+=os.read(proc.stdout.fileno(),65536)
            (out/'bank-verify.log').write_bytes(data)
        finally:
            stop_debug_process(proc)
            write_screens(out, collect_screens(out, data.decode(errors='replace')))
        text=data.decode(errors='replace')
        found=[(int(x),int(y)) for x,y in re.findall(r'T64BENCH,G3_SD_EXTENT,index=\d+,lba=(\d+),sectors=(\d+)',text)]
        if found!=extents or f'T64BENCH,G3_SD_FILE_SHA256,{expected_sha}' not in text or 'T64BENCH,G3_SD_FILE_DONE,release=0,reopen=0' not in text:
            raise RuntimeError('bank extent/SHA/release verification failed; decoder was not uploaded')
        print('Bank extent + SHA reverified in this session',flush=True)
        upload_args=[str(DEPLOYER),'-p',ftdi,'upload','--reboot','--save-type','sram','--no-shadow']
        if a.edge_timer is not None:
            import struct
            mode=int(a.edge_timer=='on') | (2 if a.edge_capture=='off' else 0)
            save=out/'edge_config.sav'
            save.write_bytes(struct.pack('>III',0x47334544,mode,mode^0xffffffff)+bytes(32768-12))
            upload_args += ['--save',str(save)]
        up=subprocess.run(upload_args+[str(rom)],capture_output=True,text=True,timeout=120)
        (out/'upload.log').write_text(up.stdout+up.stderr)
        if up.returncode: raise RuntimeError('decoder upload failed')
        session.record_rom(rom)
        proc=live.debug_process(ftdi, cwd=out)
        try:
            with (out/'guest_usb.log').open('w') as log:
                terminal,cancelled=wait_for_guest_save(proc,650,None,log,emit=print)
        finally:
            live.terminate_child(proc)
            log_path=out/'guest_usb.log'
            if log_path.is_file():
                write_screens(out, collect_screens(out, log_path.read_text(errors='replace')))
        if cancelled or terminal is None: raise RuntimeError('guest did not complete telemetry save')
        with (out/'capture.log').open('w') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            rc=live.capture(ftdi,out/'capture',elf)
        if rc: raise RuntimeError('SRAM capture failed')
        payload,sram=read_crc_checked_payload((out/'capture/telemetry.sav').read_bytes(), build=build)  # production ROM: compact records decoded to the T64BENCH text
        (out/'telemetry.txt').write_text(payload)
        lines=[line for line in payload.splitlines() if line.startswith('T64BENCH,G3_SUSTAINED_TOKEN,')]
        done=[line for line in payload.splitlines() if line.startswith('T64BENCH,G3_SUSTAINED_DONE,')]
        errors=[line for line in payload.splitlines() if line.startswith('ERROR,')]
        result={'passed':False,'errors':errors,'sram':sram,'tokens':[],'physical':True,'synthetic_untrained':synthetic}
        if len(lines)!=128 or len(done)!=1 or errors: raise RuntimeError(f'guest telemetry incomplete/errors: {len(lines)} tokens, {len(done)} done, {errors}')
        result['tokens'], mismatches = compare_tokens(lines, expected)
        result['done']=done[0];result['mismatches']=mismatches;result['passed']=not mismatches
        if meta.get('g3_runtime',{}).get('stall_probe'):
            result['stall_capture'] = parse_stall_capture((out/'guest_usb.log').read_text(errors='replace'))
        result['t75_sampler']=parse_t75_summary(payload, meta.get('g3_runtime',{}).get('sampler')=='t75-q6-rep13-full-history-v1')
        if meta.get('g3_runtime',{}).get('runtime_guard'):
            guards=[line for line in payload.splitlines() if line.startswith('T64BENCH,G3_MEMORY_GUARD,')]
            if guards != ['T64BENCH,G3_MEMORY_GUARD,checks=255,heap=ok,stack=ok']:
                raise RuntimeError(f'guard missing, corrupt, or not checked for all 255 tokens: {guards}')
            result['runtime_guard']=guards[0]
        (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
        if mismatches: raise RuntimeError(f'CPU mismatch at token {mismatches[0]["index"]}; {len(mismatches)} mismatches saved in result.json')
        session.record_result('OK')
        print('PASS: 128 physical autoregressive token IDs and logit CRCs match CPU',flush=True)


if __name__ == '__main__': main()
