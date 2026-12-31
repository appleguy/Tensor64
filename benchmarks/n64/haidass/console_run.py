#!/usr/bin/env python3
"""Run a ROM in the emulated Image C cartridge (ares-imagec, mac.local). One flux
file is the card, served read only from sector CARD_LBA. The run ends when the
guest prints ",END," or ",FAIL,".

    console_run.py MAC_ROM LOG [SECONDS [CARD_FILE]]
"""
import base64
import subprocess
import sys

EMULATOR = "/Volumes/NVM/T64-build/ares-imagec-20261229"
CARD_LBA = 15668224      # start of a card range the emulator has mapped
CARD = "/mnt/d/t64/haidass-n64-20261230/haidass-fixed-n64.bin"
SERVER = f"""
import mmap, sys
f = open({CARD!r}, 'rb')
data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
for line in sys.stdin.buffer:
    lba, n = map(int, line.split())
    at = (lba - {CARD_LBA}) * 512
    assert 0 <= at and at + n * 512 <= len(data), (lba, n)
    sys.stdout.buffer.write(data[at:at + n * 512])
    sys.stdout.buffer.flush()
"""


def main(rom, log, seconds="90", card=CARD):
    code = SERVER.replace(repr(CARD), repr(card))
    server = "import base64;exec(base64.b64decode('%s'))" % base64.b64encode(code.encode()).decode()
    with open(log, "wb") as out:
        emulator = subprocess.Popen(["fleet-ssh", "-C", EMULATOR, "mac.local", "./imagec", rom, seconds],
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=out)
        disk = subprocess.Popen(["fleet-ssh", "-C", "/mnt/d/t64", "flux", "python3", "-B", "-u", "-c",
                                 server], stdin=emulator.stdout, stdout=emulator.stdin)
        emulator.stdin.close()
        emulator.stdout.close()
        code = emulator.wait()
        disk.wait()
    print("exit", code)
    raise SystemExit(code)


if __name__ == "__main__":
    main(*sys.argv[1:])
