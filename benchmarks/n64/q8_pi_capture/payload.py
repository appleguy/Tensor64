"""Prepare and verify the two synthetic ROM payloads for the PI fixture."""

import argparse
from pathlib import Path

ROM_OFFSET = 0x60000
WEIGHTS_BYTES = 96 * 1024
SCALES_BYTES = 6 * 1024


def payload():
    for size, seed in ((WEIGHTS_BYTES, 0x9E3779B9), (SCALES_BYTES, 0x50524131)):
        for _ in range(size):
            seed ^= (seed << 13) & 0xFFFFFFFF
            seed ^= seed >> 17
            seed ^= (seed << 5) & 0xFFFFFFFF
            yield seed & 0xFF


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("generate").add_argument("out", type=Path)
    commands.add_parser("verify").add_argument("roms", type=Path, nargs="+")
    args = parser.parse_args()
    expected = bytes(payload())
    if args.command == "generate":
        args.out.write_bytes(expected)
        return

    end = ROM_OFFSET + len(expected)
    for rom in args.roms:
        image = rom.read_bytes()
        if not end <= len(image) < 1024 * 1024 or image[ROM_OFFSET:end] != expected:
            raise SystemExit(f"{rom}: misplaced payload or invalid ROM length")
        print(f"{rom}: weights=0x{ROM_OFFSET:05x} scales=0x{ROM_OFFSET + WEIGHTS_BYTES:05x}"
              f" end=0x{end:05x} rom={len(image)}")


if __name__ == "__main__":
    main()
