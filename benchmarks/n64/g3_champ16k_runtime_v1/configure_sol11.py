"""Fail-closed staged SOL11 guest/oracle address and sentinel configuration."""
from pathlib import Path

BASE_MIN = 8192
SECTORS = 4 * 24580 + 4 * 40961
BASE_MAX = 0xffffffff - SECTORS + 1
VOCAB = 16384


def configure(path: Path, base: int) -> None:
    if not BASE_MIN <= base <= BASE_MAX:
        raise ValueError(f'bank base must be in {BASE_MIN}..{BASE_MAX}')
    s = path.read_text()
    old = 'X5R_SENTINEL = 8192, X5R_BASE_LBA = 8192,'
    new = f'X5R_SENTINEL = {VOCAB}, X5R_BASE_LBA = {base}u,'
    if s.count(old) != 2:
        raise ValueError(f'{path}: SOL11 layout source drift or already configured')
    s = s.replace(old, new).replace('absent context = E_VOCAB = 8192',
                                    f'absent context = E_VOCAB = {VOCAB} (G3 overlay)')
    path.write_text(s)


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('header', type=Path)
    p.add_argument('base', type=lambda x: int(x, 0))
    a = p.parse_args()
    configure(a.header, a.base)
