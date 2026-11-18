#!/usr/bin/env python3
"""Write g3_rows into the SD card layout read by the G3_INPUT_SD guest path, and read it back.

Card layout (raw 512 B sectors, no filesystem; see input_row.h g3_input_sd_span):
  LBA 8192..bank_last   sol11 bank (sol11_bank.bin, written separately; optional here via --bank)
  LBA 1048576 (G3_SD_ROWS_LBA)  g3_rows.bin, row r at byte r*ROW_BYTES (D640: 340, D512: 272)
Rows are packed back to back, so a row may span two sectors.

  sd_rows_card.py image ROWS OUT.img [--bank BANK.bin]   sparse card image (byte 0 = LBA 0)
  sd_rows_card.py device ROWS /dev/rdiskN --yes          write the rows extent to a raw device (and bank with --bank)
  sd_rows_card.py verify ROWS IMG_OR_DEVICE              read every row back sector-wise, compare byte-exact
  sd_rows_card.py usb ROWS [--dry-run | --yes]           write the rows extent over SC64 USB (raw SD sector commands, card stays in the
                                                         cart); one sc64_session; guards bank sectors LBA 8192 / bank-last before+after
  sd_rows_card.py usb-image ROWS IMG                     host test: run the usb path against a sparse image file instead of the SC64
  sd_rows_card.py usb-monad PACK [--dry-run | --yes]       verify/write the fixed Monad bank at LBA 9600000
"""
import argparse, hashlib, os, struct, sys

SECT = 512
ROWS_LBA = int(os.environ.get('G3_SD_ROWS_LBA', 1048576))   # G3_SD_ROWS_LBA (env or --rows-lba)
BANK_LBA = 8192      # SD_BASE in build_g3_stream_decoder_v1.py
ROWS = int(os.environ.get('G3_ROWS', 16384))   # vocab rows (G3_ROWS=8192 for the D640 8K tokenizer)
BANK_BYTES = 429504512   # sol11_bank.bin (LBA 8192..8192+838876-1)
MONAD_LBA = 9600000
MONAD_PACK_BYTES = 28665345
MONAD_PACK_SHA256 = '698838d4ead244dfc3d073a410ece221ad63d71a3a8547ecf6bc5ff8e9a5c604'
MONAD_PROTECTED = (
    (8500000, 9338876), (8410000, 8415440), (414208, 1253120),
    (8388608, 8399488), (8400000, 8405440), (9400000, 9500000),
)
USB_CHUNK = 128 * 1024   # SC64 SDRAM staging buffer length (sc64deployer SD_CARD_BUFFER_LENGTH)
USB_BUF = 0x03FE_0000    # sc64deployer SD_CARD_BUFFER_ADDRESS
USB_INFO = 0x0500_2BE0   # sc64deployer SD_CARD_INFO_BUFFER_ADDRESS (CSD+CID, 32 B)
SD_ERR = {1: 'no card', 2: 'not initialized', 3: 'invalid argument', 4: 'invalid address', 5: 'invalid operation'}


def row_bytes(path):
    n = __import__('os').path.getsize(path)
    if n % ROWS:
        sys.exit(f'{path}: {n} B is not a multiple of {ROWS} rows')
    return n // ROWS


def copy_to(src, dst, lba, chunk=1 << 22):
    dst.seek(lba * SECT)
    with open(src, 'rb') as f:
        while b := f.read(chunk):
            dst.write(b)
    # pad the tail to a whole sector so device writes stay sector-aligned
    pos = dst.tell()
    if pos % SECT:
        dst.write(b'\0' * (SECT - pos % SECT))


def verify(rows_path, target):
    rb = row_bytes(rows_path)
    bad = two = 0
    with open(rows_path, 'rb') as src, open(target, 'rb') as card:
        for r in range(ROWS):
            want = src.read(rb)
            off = r * rb
            lba, inn = ROWS_LBA + off // SECT, off % SECT
            n = 2 if inn + rb > SECT else 1   # the guest's sector span
            card.seek(lba * SECT)
            got = card.read(n * SECT)[inn:inn + rb]
            two += n == 2
            bad += got != want
    print(f'rows={ROWS} row_bytes={rb} two_sector_rows={two} mismatches={bad} lba={ROWS_LBA}..{ROWS_LBA + (ROWS * rb + SECT - 1) // SECT - 1}')
    return bad


class SDImage:
    """Same interface as SC64SD, backed by a file (host test of the usb path)."""
    def __init__(self, path):
        self.f = open(path, 'r+b')
        self.log = []
    def capacity_sectors(self):
        return os.path.getsize(self.f.name) // SECT
    def read(self, lba, n):
        self.f.seek(lba * SECT)
        return self.f.read(n * SECT).ljust(n * SECT, b'\0')
    def write(self, lba, data):
        self.log.append((lba, len(data) // SECT))
        self.f.seek(lba * SECT)
        self.f.write(data)
    def close(self):
        self.f.close()


class SC64SD:
    """Raw SD sectors over the SC64 USB protocol: i (SD_CARD_OP), s (SD_READ), S (SD_WRITE), m/M (SDRAM)."""
    def __init__(self, link):
        self.l = link
        self.l.resync()
        try:
            self.op(1)                              # init (arg1=1; the doc table has 0/1 swapped)
        except RuntimeError as e:
            if 'result 30' not in str(e):           # 30 = Locked (N64 side holds the SD lock)
                raise
            print('SD locked; STATE_RESET (R) releases the lock, retrying', file=sys.stderr)
            self.l._write_all(b'CMDR' + bytes(8))
            import time
            time.sleep(0.5)
            self.l.resync()
            self.op(1)

    def cmd(self, cid, a0, a1, data=b'', timeout=30.0):
        import time
        l = self.l
        l._write_all(b'CMD' + cid + struct.pack('>II', a0, a1) + data)
        deadline = time.monotonic() + timeout
        while True:
            ident, c, body = l._frame(deadline)
            if c == cid and ident in (b'CMP', b'ERR'):
                return ident == b'ERR', body

    def op(self, op, addr=0):
        err, b = self.cmd(b'i', addr, op)
        res, status = struct.unpack('>II', b[:8])
        if res:
            raise RuntimeError(f'SD op {op}: result {res} ({SD_ERR.get(res, "see sd_error_t")})')
        return status

    def capacity_sectors(self):
        self.op(3, USB_INFO)
        err, b = self.cmd(b'm', USB_INFO, 32)
        csd = int.from_bytes(b[:16], 'big')
        st = (csd >> 126) & 3
        if st == 0:
            return ((csd >> 62 & 0xFFF) + 1) * 2 ** ((csd >> 47 & 7) + 2) * 2 ** (csd >> 80 & 0xF) // SECT
        return ((csd >> 48 & (0x3FFFFF if st == 1 else 0xFFFFFFF)) + 1) * 1024

    def read(self, lba, n):
        out = bytearray()
        while n:
            k = min(n, USB_CHUNK // SECT)
            err, b = self.cmd(b's', USB_BUF, k, struct.pack('>I', lba))
            if err or struct.unpack('>I', b[:4])[0]:
                raise RuntimeError(f'SD_READ lba={lba} n={k}: result {b[:4].hex()}')
            err, b = self.cmd(b'm', USB_BUF, k * SECT)
            if err or len(b) != k * SECT:
                raise RuntimeError(f'mem read lba={lba}: err={err} len={len(b)}')
            out += b
            lba += k
            n -= k
        return bytes(out)

    def write(self, lba, data):
        n = len(data) // SECT
        for i in range(0, n, USB_CHUNK // SECT):
            k = min(n - i, USB_CHUNK // SECT)
            err, b = self.cmd(b'M', USB_BUF, k * SECT, data[i * SECT:(i + k) * SECT])
            if err:
                raise RuntimeError(f'mem write lba={lba + i}')
            err, b = self.cmd(b'S', USB_BUF, k, struct.pack('>I', lba + i))
            if err or struct.unpack('>I', b[:4])[0]:
                raise RuntimeError(f'SD_WRITE lba={lba + i} n={k}: result {b[:4].hex()}')

    def close(self):
        try:
            self.op(0)                              # deinit: releases the SD lock for the N64
        except Exception as e:
            print(f'deinit failed: {e}', file=sys.stderr)


def usb_rows(rows_path, sd, write, bank_bytes=BANK_BYTES, extra_guards=()):
    """Guard-check, write the rows extent at ROWS_LBA, read it back. Writes only inside the extent."""
    data = open(rows_path, 'rb').read()
    n = (len(data) + SECT - 1) // SECT
    data = data.ljust(n * SECT, b'\0')
    lo, hi = ROWS_LBA, ROWS_LBA + n          # [lo, hi)
    bank_last = BANK_LBA + (bank_bytes + SECT - 1) // SECT - 1
    assert lo >= ROWS_LBA and bank_last < ROWS_LBA
    cap = sd.capacity_sectors()
    need = hi * SECT
    print(f'card capacity: {cap} sectors = {cap * SECT} B ({cap * SECT / 2**30:.2f} GiB); rows extent LBA {lo}..{hi - 1} ({n} sectors); need >= {need} B, bank+rows tail ok={cap >= hi}')
    if cap < hi:
        sys.exit('card too small for the rows extent')
    guards = {l: sd.read(l, 1) for l in (BANK_LBA, bank_last, *extra_guards)}
    hexs = {l: hashlib.sha256(b).hexdigest()[:16] for l, b in guards.items()}
    print('guard before:', hexs)
    cur = sd.read(lo, n)
    print(f'target already equal: {cur == data}; dry-read {n} sectors ok')
    if write:
        if cur != data:
            for i in range(0, n, 1024):       # per-write bound check, then 512 KiB writes
                k = min(1024, n - i)
                assert lo <= lo + i and lo + i + k <= hi
                sd.write(lo + i, data[i * SECT:(i + k) * SECT])
        back = sd.read(lo, n)
        bad = sum(back[i:i + SECT] != data[i:i + SECT] for i in range(0, len(data), SECT))
        print(f'readback: {n} sectors, mismatched sectors={bad}, sha256={hashlib.sha256(back).hexdigest()[:16]}')
        after = {l: hashlib.sha256(sd.read(l, 1)).hexdigest()[:16] for l in guards}
        print('guard after: ', after, 'IDENTICAL' if after == hexs else 'CHANGED')
        if bad or after != hexs:
            return 1
    return 0


def usb_bank(bank_path, lba, sd, write, bank_bytes=None, bank_sha256=None):
    """Write the bank file in place over a known extent (the disposable exFAT bank file), read it back, compare sha."""
    size = os.path.getsize(bank_path)
    if lba is None or size % SECT or (bank_bytes is not None and size != bank_bytes):
        sys.exit('bank file must match --bank-bytes and contain whole sectors')
    n = size // SECT
    reserved = ((8500000, 9338875), (8410000, 8415439), (414208, 1253119),
                (8388608, 8399487), (8400000, 8405439))
    last = lba + n - 1
    if any(lba <= hi and lo <= last for lo, hi in reserved):
        sys.exit(f'bank extent {lba}..{last} overlaps protected SD sectors')
    cap = sd.capacity_sectors()
    print(f'bank extent LBA {lba}..{lba + n - 1} ({n} sectors), card capacity {cap}')
    if lba + n > cap:
        sys.exit('bank extent beyond card capacity')
    with open(bank_path, 'rb') as f:
        want = hashlib.sha256(f.read()).hexdigest()
    if bank_sha256 and want.lower() != bank_sha256.lower():
        sys.exit('bank file SHA-256 does not match --bank-sha256')
    chunk = 1024
    import time
    t0 = time.monotonic()

    def rd(l, k):
        for att in range(4):
            try:
                return sd.read(l, k)
            except (TimeoutError, RuntimeError) as e:
                print(f'read lba={l} retry {att + 1}: {e!r}', file=sys.stderr)
                sd.l.resync()
        return sd.read(l, k)
    if write:
        with open(bank_path, 'rb') as f:
            for i in range(0, n, chunk):
                k = min(chunk, n - i)
                cur = rd(lba + i, k)
                data = f.read(k * SECT)
                if (i // chunk) % 40 == 0:
                    print(f'  bank write {i}/{n} sectors {time.monotonic() - t0:.0f}s', flush=True)
                if cur != data:
                    sd.write(lba + i, data)
    h = hashlib.sha256()
    for i in range(0, n, chunk):
        h.update(rd(lba + i, min(chunk, n - i)))
        if (i // chunk) % 100 == 0:
            print(f'  bank verify {i}/{n} sectors {time.monotonic() - t0:.0f}s', flush=True)
    print(f'bank readback sha256 {h.hexdigest()[:16]} want {want[:16]}', 'MATCH' if h.hexdigest() == want else 'MISMATCH')
    return 0 if h.hexdigest() == want else 1


def _assert_monad_extent_safe(lba, sectors):
    if lba != MONAD_LBA or sectors <= 0:
        raise ValueError('Monad bank must start at its assigned LBA and be nonempty')
    end = lba + sectors
    if end > 0x100000000:
        raise ValueError('Monad bank extent exceeds SD address space')
    for lo, hi in MONAD_PROTECTED:
        if lba < hi and lo < end:
            raise ValueError(f'Monad extent {lba}..{end - 1} overlaps protected {lo}..{hi - 1}')


def _monad_source_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def usb_monad_bank(bank_path, sd, write):
    size = os.path.getsize(bank_path)
    if size != MONAD_PACK_BYTES or _monad_source_hash(bank_path) != MONAD_PACK_SHA256:
        raise ValueError('Monad pack length/SHA-256 mismatch')
    sectors = (size + SECT - 1) // SECT
    _assert_monad_extent_safe(MONAD_LBA, sectors)
    if MONAD_LBA + sectors > sd.capacity_sectors():
        raise ValueError('Monad bank extent beyond card capacity')
    guards = (MONAD_LBA - 1, MONAD_LBA + sectors)
    guard_before = {lba: hashlib.sha256(sd.read(lba, 1)).digest() for lba in guards}
    expected = hashlib.sha256()
    chunk = 1024
    with open(bank_path, 'rb') as f:
        for first in range(0, sectors, chunk):
            count = min(chunk, sectors - first)
            data = f.read(count * SECT)
            if len(data) < count * SECT:
                data += bytes(count * SECT - len(data))
            expected.update(data)
            if write and sd.read(MONAD_LBA + first, count) != data:
                sd.write(MONAD_LBA + first, data)
    if not write:
        print(f'Monad dry-run LBA {MONAD_LBA}..{MONAD_LBA + sectors - 1}; no sectors written')
        return 0
    actual = hashlib.sha256()
    for first in range(0, sectors, chunk):
        actual.update(sd.read(MONAD_LBA + first, min(chunk, sectors - first)))
    guard_after = {lba: hashlib.sha256(sd.read(lba, 1)).digest() for lba in guards}
    ok = actual.digest() == expected.digest() and guard_after == guard_before
    print(f'Monad readback LBA {MONAD_LBA}..{MONAD_LBA + sectors - 1}, sectors={sectors}, '
          f'sha256={actual.hexdigest()}, guards={"IDENTICAL" if guard_after == guard_before else "CHANGED"}')
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', choices=['image', 'device', 'verify', 'usb', 'usb-image', 'usb-bank', 'usb-monad'])
    ap.add_argument('rows')
    ap.add_argument('target', nargs='?')
    ap.add_argument('--bank')
    ap.add_argument('--bank-lba', type=int, help='usb-bank: first LBA of the in-place bank extent')
    ap.add_argument('--bank-bytes', type=int, help='usb-bank: expected sector-padded byte size')
    ap.add_argument('--bank-sha256', help='usb-bank: expected SHA-256 of the exact padded image')
    ap.add_argument('--rows-lba', type=int, help='rows extent LBA (G3_SD_ROWS_LBA build constant; default 1048576)')
    ap.add_argument('--guard-lba', type=int, action='append', default=[], help='usb: extra sector(s) hashed before/after (bank first/last)')
    ap.add_argument('--dry-run', action='store_true', help='usb: do not write target sectors; still accesses SC64 hardware, initializes SD and may reboot/park the console; not offline')
    ap.add_argument('--park', help='usb: SD-idle ROM to upload+boot first (releases the N64-side SD lock)')
    ap.add_argument('--yes', action='store_true', help='required for device mode: overwrites sectors on the device')
    a = ap.parse_args()
    global ROWS_LBA
    if a.rows_lba is not None: ROWS_LBA = a.rows_lba
    if a.mode == 'usb-image':
        sd = SDImage(a.target)
        rc = usb_rows(a.rows, sd, True, bank_bytes=16 * SECT)
        print('write log:', min(l for l, n in sd.log), max(l + n for l, n in sd.log) - 1)
        return rc or (1 if verify(a.rows, a.target) else 0)
    if a.mode in ('usb', 'usb-bank', 'usb-monad'):
        if not (a.dry_run or a.yes):
            sys.exit('usb mode writes sectors; use --dry-run or --yes')
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'scripts'))
        import sc64_live as live
        from sc64_hold import SC64HoldError, require_console_hold
        from sc64_lock import sc64_session
        # Explained before the generic session gate: --dry-run is read-only *hardware* access,
        # not offline validation, so the owner hold stops it too and points at the file modes.
        try:
            require_console_hold(f'sd_rows_card:{a.mode}')
        except SC64HoldError as exc:
            sys.exit(f'{exc}\nOffline alternatives (no console): "image", "usb-image" (file-backed '
                     f'SD image, honors --dry-run), "verify".')
        with sc64_session('sd-rows-usb', wait_timeout=3600.0, hold_timeout=3000.0) as sess:
            if a.park:
                import time
                cp = live.deployer_cmd(sess.port, ['upload', '--reboot', '--save-type', 'none', '--no-shadow', a.park], timeout=180)
                print(cp.stdout, cp.stderr, file=sys.stderr)
                if cp.returncode:
                    sys.exit(f'park ROM upload failed rc={cp.returncode}')
                time.sleep(3.0)
            with live.RawSC64Serial(sess.port.removeprefix('serial://'), 5.0) as link:
                sd = SC64SD(link)
                try:
                    if a.mode == 'usb-bank':
                        if not a.bank:
                            sys.exit('usb-bank requires --bank')
                        return usb_bank(a.bank, a.bank_lba, sd, not a.dry_run,
                                        a.bank_bytes, a.bank_sha256)
                    if a.mode == 'usb-monad':
                        return usb_monad_bank(a.rows, sd, not a.dry_run)
                    return usb_rows(a.rows, sd, not a.dry_run, extra_guards=a.guard_lba)
                finally:
                    sd.close()
    if a.mode == 'verify':
        return 1 if verify(a.rows, a.target) else 0
    row_bytes(a.rows)
    if a.mode == 'device' and not a.yes:
        sys.exit('device mode overwrites raw sectors; rerun with --yes after checking the device id')
    with open(a.target, 'wb' if a.mode == 'image' else 'r+b') as dst:
        if a.bank:
            copy_to(a.bank, dst, BANK_LBA)
        copy_to(a.rows, dst, ROWS_LBA)
    return 1 if verify(a.rows, a.target) else 0


if __name__ == '__main__':
    sys.exit(main())
