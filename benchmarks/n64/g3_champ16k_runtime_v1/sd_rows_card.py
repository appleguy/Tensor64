#!/usr/bin/env python3
"""Write g3_rows into the SD card layout read by the G3_INPUT_SD guest path, and read it back.

Card layout (raw 512 B sectors, no filesystem; see input_row.h g3_input_sd_span):
  LBA 8192..bank_last   sol11 bank (sol11_bank.bin, written separately; optional here via --bank)
  LBA 1048576 (G3_SD_ROWS_LBA)  g3_rows.bin, row r at byte r*ROW_BYTES (D640: 340, D512: 272)
Rows are packed back to back, so a row may span two sectors.

  sd_rows_card.py image ROWS OUT.img [--bank BANK.bin]   sparse card image (byte 0 = LBA 0)
  sd_rows_card.py device ROWS /dev/rdiskN --yes          write the rows extent to a raw device (and bank with --bank)
  sd_rows_card.py verify ROWS IMG_OR_DEVICE              read every row back sector-wise, compare byte-exact
"""
import argparse, sys

SECT = 512
ROWS_LBA = 1048576   # G3_SD_ROWS_LBA
BANK_LBA = 8192      # SD_BASE in build_g3_stream_decoder_v1.py
ROWS = 16384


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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', choices=['image', 'device', 'verify'])
    ap.add_argument('rows')
    ap.add_argument('target')
    ap.add_argument('--bank')
    ap.add_argument('--yes', action='store_true', help='required for device mode: overwrites sectors on the device')
    a = ap.parse_args()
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
