"""Fail-closed staged SOL11 guest/oracle address and sentinel configuration."""
from pathlib import Path

BASE_MIN = 8192
SECTORS = 4 * 24580 + 4 * 40961
BASE_MAX = 0xffffffff - SECTORS + 1
VOCAB = 16384


def validate_extents(extents):
    if not isinstance(extents, list) or not 1 <= len(extents) <= 32:
        raise ValueError('expected 1..32 extents')
    result = []
    for item in extents:
        if not isinstance(item, (list, tuple)) or len(item) != 2 or any(type(x) is not int for x in item):
            raise ValueError('each extent must be [lba, sectors]')
        lba, count = item
        if lba < BASE_MIN or count <= 0 or lba + count > 0x100000000:
            raise ValueError('extent out of range')
        if any(lba < prev + size and prev < lba + count for prev, size in result):
            raise ValueError('overlapping extents')
        result.append((lba, count))
    if sum(n for _, n in result) != SECTORS:
        raise ValueError('extent sector count does not match bank')
    return result


def configure(path: Path, base: int, extents=None) -> None:
    if not BASE_MIN <= base <= BASE_MAX:
        raise ValueError(f'bank base must be in {BASE_MIN}..{BASE_MAX}')
    s = path.read_text()
    old = 'X5R_SENTINEL = 8192, X5R_BASE_LBA = 8192,'
    new = f'X5R_SENTINEL = {VOCAB}, X5R_BASE_LBA = {base}u,'
    if s.count(old) != 2:
        raise ValueError(f'{path}: SOL11 layout source drift or already configured')
    s = s.replace(old, new).replace('absent context = E_VOCAB = 8192',
                                    f'absent context = E_VOCAB = {VOCAB} (G3 overlay)')
    if extents is not None:
        extents = validate_extents(extents)
        if base != BASE_MIN:
            raise ValueError('extent mode uses virtual base 8192')
        old_end = 'X5R_LAST_LBA = X5R_BASE_LBA + 4 * X5R_SECTORS_O2 + 4 * X5R_SECTORS_O3 - 1,'
        if s.count(old_end) != 2:
            raise ValueError('SOL11 end LBA source drift')
        s = s.replace(old_end, f'X5R_LAST_LBA = {max(lba + n - 1 for lba, n in extents)}u,')
        anchor = '    return start + idx / (uint32_t)X5R_PER_SECTOR;'
        if s.count(anchor) != 1:
            raise ValueError('SOL11 lookup source drift')
        lines = ['    uint32_t offset = start - X5R_BASE_LBA + idx / (uint32_t)X5R_PER_SECTOR;']
        for lba, count in extents:
            lines.extend([f'    if (offset < {count}u) return {lba}u + offset;', f'    offset -= {count}u;'])
        lines.append('    return 0; /* impossible after the checked full-coverage extent list */')
        s = s.replace(anchor, '\n'.join(lines))
    path.write_text(s)


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('header', type=Path)
    p.add_argument('base', type=lambda x: int(x, 0))
    a = p.parse_args()
    configure(a.header, a.base)
