#!/usr/bin/env python3
"""Single-owner L1 data path capture. The host must have the adopted rollback and demo.

Run only in a pinned Mac Pro stage. This never flashes the cartridge. An SC64
firmware backup uses cart SDRAM, so restore the demo even on a failed comparison.
Only an explicitly qualified story can be left on screen after a clean capture.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import re
import selectors
import socket
import struct
import subprocess
import sys
import time
import uuid
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'benchmarks/n64/rdram_c2k_dma_probe'))
from sc64_lock import require_rom_status, sc64_session
from sc64_hold import require_console_hold

SERIAL = 'SC64A9NQ69'
FPGA = 'e2b381b7769a46ea756385eac49046c521a5edc6808a5a7867a19456f74e2408'
ROLLBACK = 'a7f0b05b42ce92c67a452010dc5fa94a5cd49fc0cc9d9fd05a4a50f7ab00b6aa'
DEMO = '789c88f15d5b35b90947a4c7070f57e283c3be0a6fe8fec485c24312a0e898f0'
TOOL = '8afdb0a9b08f25b383cfa3a110577a98b25c4df0539a52b8ffb22457703c2908'
H = Path.home() / 'T64-build'
OLD = H / 'scan32-v4'
DEPLOY = OLD / 'dist/summercart64_payload/host-tools/sc64deployer'
PEBBLE = OLD / 'w5gptq/pebble25_demo.z64'
PACKAGE = H / 'e8-trial-20261211/sc64-e3fix-rollback-of-record-20261210.bin'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stamp():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def need(condition, why):
    if not condition:
        raise ValueError(why)


def parts(data):
    """SC64 Update v2, CRC every section, compare binary payloads without metadata."""
    need(data[:16] == b'SC64 Update v2.0', 'unexpected update format')
    off, entries = 16, {}
    while off < len(data):
        tag, jump, crc, size = struct.unpack_from('<4I', data, off)
        end = off + 8 + jump
        need(0 < size <= jump-8 and end <= len(data) and tag not in entries, 'bad chunk')
        payload = data[off+16:off+16+size]
        need(zlib.crc32(payload) == crc, f'CRC fail for chunk {tag}')
        entries[tag] = hashlib.sha256(payload).hexdigest()
        off = end
    need({2, 3, 4} <= entries.keys(), 'incomplete firmware backup')
    return entries


def expected_backup(data):
    """The updater accepts the .jed payload. The backup includes zeroed unused pages."""
    need(hashlib.sha256(data).hexdigest() == ROLLBACK, 'rollback drift')
    expected = parts(data)
    off = 16
    while off < len(data):
        tag, jump, _, size = struct.unpack_from('<4I', data, off)
        if tag == 3:
            payload = data[off+16:off+16+size]
            need(size == 0x19160 and hashlib.sha256(payload).hexdigest() == FPGA, 'wrong JEDEC payload')
            expected[3] = hashlib.sha256(payload + bytes(0x2BFC0-size)).hexdigest()
            break
        off += 8+jump
    return {k: expected[k] for k in (2, 3, 4)}


def save(path, item):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w') as f:
        json.dump(item, f, indent=2, sort_keys=True)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def listen(port, out, meta, seconds=65):
    log = out/'panel-guest-20261212.log'
    end = time.monotonic() + seconds
    pending, terminal = b'', None
    with log.open('xb') as raw, selectors.DefaultSelector() as sel:
        raw.write(f"T64RUNNER,SESSION,id={meta['id']}\nROM_SHA256={meta['rom_sha256']}\n".encode())
        raw.flush()
        os.fsync(raw.fileno())
        with subprocess.Popen([str(DEPLOY), '-p', port, 'debug', '--no-writeback'], cwd=out,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              bufsize=0) as p:
            try:
                sel.register(p.stdout, selectors.EVENT_READ)
                while not terminal and time.monotonic() < end:
                    if not sel.select(max(0, end - time.monotonic())):
                        break
                    block = os.read(p.stdout.fileno(), 65536)
                    if not block:
                        break
                    raw.write(block)
                    lines = (pending+block).split(b'\n')
                    pending = lines.pop()
                    for line in lines:
                        if line.startswith((b'LDEC,DONE,', b'LBOOT,DONE,', b'GQAX,DONE,', b'WFOUR,DONE,', b'CEIL,DONE,', b'PANEL,DONE,', b'PANEL,PREFAIL,', b'ERROR,', b'T64BENCH,CRASH')):
                            terminal = line.strip().decode(errors='replace')
                        if line.startswith((b'LDEC,', b'LBOOT,', b'GQAX,BOOT,', b'GQAX,START,', b'GQAX,DONE,', b'WFOUR,START,', b'WFOUR,DONE,', b'CEIL,START,', b'CEIL,DONE,', b'PANEL,MAP,', b'PANEL,START,', b'PANEL,DONE,', b'PANEL,PREFAIL,')):
                            print(line.decode(errors='replace').strip(), flush=True)
            finally:
                if p.poll() is None:
                    p.terminate()
                    try:
                        p.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        p.kill()
                        p.wait(timeout=3)
                raw.flush()
                os.fsync(raw.fileno())
    meta.update(terminal=terminal, log_sha256=sha(log))
    return log


def guard_reference(rom_sha, guards):
    """Bind each page count, planned write, transfer count and position to the build."""
    return hashlib.sha256(json.dumps([rom_sha, guards], sort_keys=True).encode()).hexdigest()


def verify_story(item, rom_sha, installed, reference=None):
    """The previous physical receipt and the new session must pass the same checks."""
    v, r = item['verified'], item['readback']
    need(item['schema'] == 't64.phys.panel.1' and item['gateware'] == 'E3fix-ceea59df'
         and {str(k): v for k, v in item['installed'].items()} == {str(k): v for k, v in installed.items()}
         and item['pi'] == [5, 3, 15, 0]
         and item['ri_changes'] is False and item['terminal'] == 'LDEC,DONE,1,1,128'
         and v['rom'] == item['rom_sha256'] == rom_sha and v['log'] == item['log_sha256']
         and v['evidence'] == 'PHYS', 'wrong story identity')
    need(v['positions'] == 128 and type(v['prompt_length']) is int and 1 <= v['prompt_length'] < 128
         and type(v['generated']) is int and v['generated'] == 129 - v['prompt_length']
         and v['wire'] == r['wire'] == 2 and v['gqa_rsp'] and v['pipeline']
         and len(v['page_guard']) == 129
         and all(p['checks'] > 0 and 0 <= p['restored'] <= p['checks']
                 and p['repairs'] == 0 for p in v['page_guard']),
         'incomplete story or bus recovery')
    guards = v['page_guard']
    # Wire 2 sends the high half twice. If both halves were equal already
    # the guard still checks the word but issues no write. Permit such cases
    # only with the complete, ROM-matched reference and transfer-start checks.
    if reference or any('starts' in p for p in guards):
        need([p.get('starts') for p in guards] == [33] + [219]*128
             and [p.get('position') for p in guards] == [128, *range(128)]
             and guard_reference(rom_sha, guards) == (reference or item.get('guard_reference')),
             'wrong transfer reference')
    else:
        need(all(p['checks'] == p['restored'] for p in guards), 'unbound guard history')
    need(v['capsule'] == r['model'] and r['sha256'] == item['panel']
         and r['reconstructed'] is True and r['mailbox_bytes'] == 153600
         and r['mailbox_offset'] == 0x3800000 and r['unexplained'] == 0,
         'story readback')


def previous_story(path, installed, target=None, reference=None):
    item = json.loads(path.read_bytes())
    verify_story(item, target or item['rom_sha256'], installed, reference)
    need(item['status'] == 'passed' and item['finished'], 'unfinished session')
    if target is None:
        need(item.get('parked') == item['panel'] and 'restore_started' not in item,
             'previous session did not leave this demo on screen')
    else:
        need(item.get('restored') == DEMO and 'parked' not in item,
             'qualify with a successful rollback first')
    return item


def physical(rom, expect, out, tag, smoke=False, check_only=False, *, idle_tv=False, from_idle=False):
    need(socket.gethostname() == 'mac.lan' and platform.system() == 'Darwin', 'wrong host')
    need(sha(DEPLOY) == TOOL and sha(PEBBLE) == DEMO and sha(PACKAGE) == ROLLBACK, 'wrong tools or demo')
    expected = expected_backup(PACKAGE.read_bytes())
    ref = parts(PACKAGE.read_bytes())
    need(ref[3] == FPGA, 'wrong rollback')
    require_rom_status(rom)
    body = rom.read_bytes()
    versions = [v for v in (2, 3) if f'PANEL,START,{v},E3fix-ceea59df,'.encode() in body]
    core = b'CEIL,START,v=2,gateware_required=E3fix-ceea59df,' in body
    w4_versions = [v for v in range(1, 12) if f'WFOUR,START,{v},E3fix-ceea59df,'.encode() in body]
    need(len(w4_versions) <= 1, 'ambiguous W4 version')
    w4 = bool(w4_versions)
    gqa = b'GQAX,START,1,E3fix-ceea59df,' in body
    decoder = b'LDEC,START,1,E3fix-ceea59df,' in body
    boot = b'LBOOT,START,1,E3fix-ceea59df,' in body
    need(sha(rom) == expect and len(versions)+int(core)+int(w4)+int(gqa)+int(boot)+int(decoder)==1
         and not ((core or w4 or gqa or boot or decoder) and smoke), 'wrong ROM')
    if core:
        sys.path.insert(0, str(ROOT / 'benchmarks/n64/aggressive_core_probe'))
        from score_ares import score
    elif decoder:
        sys.path.insert(0, str(ROOT / 'benchmarks/n64/l1_decoder'))
        from score_decode import check as check_decoder, media_check
        manifest = ROOT / 'manifest.json'
        media_check(rom, manifest)
    elif boot:
        sys.path.insert(0, str(ROOT / 'benchmarks/n64/l1_boot_probe'))
        from score_boot import check as check_boot, media_check
        manifest = ROOT / 'manifest.json'
        media_check(rom, manifest)
    elif gqa:
        sys.path.insert(0, str(ROOT / 'benchmarks/n64/l1_gqa_probe'))
        from score_gqa import check as check_gqa
    elif w4:
        sys.path.insert(0, str(ROOT / 'benchmarks/n64/l1_w4_probe'))
        from score_l1w4 import check as check_w4
    else:
        from verify import check
    # Receipts travel inside the pinned stage with the host scripts and ROM.
    prior = previous_story(ROOT / 'from-idle.json', expected) if from_idle else None
    if idle_tv:
        need(decoder and not smoke, 'only the story decoder can stay visible')
        reference = None
        if (ROOT / 'functional.log').exists():
            emu = check_decoder(ROOT / 'functional.log', rom, manifest)
            need(emu['evidence'] == 'EMU' and emu['rom'] == expect and emu['wire'] == 2,
                 'wrong emulator reference')
            reference = guard_reference(expect, emu['page_guard'])
        qualifier = previous_story(ROOT / 'qualified.json', expected, expect, reference)
    # This console uses the existing scan32 controller record. Honor any additional active hold.
    if 'T64_SC64_HOLD_PATH' in os.environ or Path('/Volumes/NVM/Tensor64-Private/state/sc64-console-hold.json').exists():
        require_console_hold('l1_panel_default')
    os.environ['T64_SC64_HOLD_PATH'] = str(OLD / 'state/cdb3-hold.json')
    require_console_hold('l1_panel')
    if check_only:
        print(json.dumps(dict(rollback=ref, tool=TOOL, demo=DEMO, rom=expect)))
        return
    out.mkdir(mode=0o700, parents=True)
    receipt = out / 'l1-console-receipt-20261212.json'
    meta = dict(schema='t64.phys.panel.1', started=stamp(), status='pending', id=str(uuid.uuid4()),
                tag=tag, host=socket.gethostname(), tool_sha256=TOOL, restore_expected=DEMO,
                reference=ref, expected_backup=expected, rollback=ROLLBACK, rom_sha256=expect, smoke=smoke,
                ri_changes=False, pi=[5, 3, 15, 0], gateware='E3fix-ceea59df', boot='warm',
                source={str(p.relative_to(ROOT)):sha(p) for p in sorted(ROOT.rglob('*.py'))})
    if idle_tv:
        meta['qualified_by'] = qualifier['id']
    if prior:
        meta['from_idle'] = prior['id']
    save(receipt, meta)
    port = None

    def run(name, argv, limit=35):
        cp = subprocess.run([str(DEPLOY)]+(['-p', port] if port else [])+argv,
                            stdin=subprocess.PIPE, capture_output=True, cwd=out, timeout=limit)
        data = cp.stdout + cp.stderr
        (out/(name+'-20261212.log')).write_bytes(data)
        need(cp.returncode == 0, f'{name} rc={cp.returncode}')
        return data.decode(errors='replace')

    def dump(name, expected):
        target = out/(name+'-20261212.z64')
        run(name, ['dump', '0x00000000', hex(expected.stat().st_size), str(target)], 80)
        actual = sha(target)
        meta[name] = actual
        save(receipt, meta)
        if (boot or decoder) and name == 'panel':
            # The SC64 USB logger writes its own mailbox into cart SDRAM.
            # Still require both model extents and all other ROM bytes exact.
            meta['readback'] = media_check(expected, manifest, target)
            save(receipt, meta)
        else:
            need(actual == sha(expected), 'cart bytes differ at '+name)

    def upload(name, path):
        run(name, ['upload', '--reboot','--save-type','sram','--no-shadow', str(path)], 100)

    try:
        with sc64_session('L1 PI/SP panel '+tag, wait_timeout=25, hold_timeout=615, preflight_ping=True,
                          teardown_reboot=False) as session:
            need(session.port.endswith(SERIAL), 'different physical console')
            meta.update(ident=session.identify(), connected=stamp(), device=session.port)
            devices = run('list', ['list'])
            ports = re.findall(r'at port \[(ftdi://[^\]]+)\]', devices)
            if not ports:
                ports = re.findall(r'at port \[(serial://[^\]]+)\]', devices)
            need(len(ports)==1 and SERIAL in devices, 'ambiguous device')
            port = ports[0]
            meta['port'] = port
            run('before', ['info'])
            # A live console owner can be detected independently of the lock.
            if prior:
                path = out/'prior-20261212.z64'
                run('prior', ['dump', '0x00000000', hex(66945024), str(path)], 80)
                meta['prior'] = sha(path)
                need(meta['prior'] == prior['parked'], 'previous TV bytes changed')
                save(receipt, meta)
            else:
                dump('prior', PEBBLE)
            keep = False
            try:
                fw = out/'sc64-installed-20261212.bin'
                run('backup', ['firmware','backup',str(fw)], 60)
                present = parts(fw.read_bytes())
                meta.update(installed=present, backup_sha256=sha(fw))
                save(receipt, meta)
                need(present == expected, 'unexpected installed firmware')
                print('Installed FPGA matched', present[3], flush=True)
                upload('upload', rom)
                meta.update(uploaded=stamp())
                try:
                    log = listen(port, out, meta, 315 if decoder else 150 if boot or core or w4 or gqa or versions[0] == 3 else 65)
                finally:
                    dump('panel', rom)
                data = log.read_text(errors='replace').splitlines()
                need(not any(l.startswith(('ERROR,','T64BENCH,CRASH')) for l in data), 'guest error')
                if core:
                    meta['verified'] = score(log, rom, console_session=meta['id'])
                elif decoder:
                    meta['verified'] = check_decoder(log, rom, manifest, console_session=meta['id'])
                elif boot:
                    meta['verified'] = check_boot(log, rom, manifest, console_session=meta['id'])
                elif gqa:
                    meta['verified'] = check_gqa(log, rom, console_session=meta['id'])
                elif w4:
                    meta['verified'] = check_w4(log, rom, console_session=meta['id'])
                else:
                    meta['verified'] = check(data, smoke)
                    need(meta['verified'].get('panel_version', 2)==versions[0], 'wrong panel version')
                if idle_tv:
                    if reference:
                        meta['guard_reference'] = reference
                    verify_story(meta, expect, expected)
                    meta['parked'] = meta['panel']
                save(receipt, meta)
                keep = idle_tv
            finally:
                if not keep:
                    meta.pop('parked', None)
                    meta['restore_started'] = stamp()
                    upload('restore', PEBBLE)
                    dump('restored', PEBBLE)
                    meta['restored_at'] = stamp()
                    save(receipt, meta)
                    print('Restored and read back', meta['restored'], flush=True)
        meta['status'] = 'passed'
    except BaseException as exc:
        meta.update(status='failed', failure=str(exc))
        raise
    finally:
        meta['finished'] = stamp()
        save(receipt, meta)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('rom', type=Path)
    p.add_argument('sha256')
    p.add_argument('out', type=Path)
    p.add_argument('--offline', action='store_true')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--idle-tv', action='store_true')
    p.add_argument('--from-idle', action='store_true')
    a = p.parse_args()
    physical(a.rom.resolve(), a.sha256, a.out.resolve(), a.out.name, a.smoke, a.offline,
             idle_tv=a.idle_tv, from_idle=a.from_idle)


if __name__ == '__main__':
    main()
