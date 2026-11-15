"""Fail-closed staged SOL11 guest/oracle address and sentinel configuration."""
from pathlib import Path

BASE_MIN = 8192
SECTORS = 4 * 24580 + 4 * 40961
BASE_MAX = 0xffffffff - SECTORS + 1
VOCAB = 16384


def geometry_sectors(geometry=None):
    if geometry is None:
        return SECTORS
    rows, slots = geometry['rows'], geometry['slots']
    if len(rows) != 8 or rows[:4] != [rows[0]]*4 or rows[4:] != [rows[4]]*4 or any(type(n) is not int or n <= 0 for n in rows) or slots != 15 or geometry['stride'] != 34 or not geometry['exact_fp16']:
        raise ValueError('unsupported trained Engram geometry')
    return sum((n + slots - 1)//slots for n in rows)


def validate_extents(extents, sectors=SECTORS):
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
    if sum(n for _, n in result) != sectors:
        raise ValueError('extent sector count does not match bank')
    return result


def configure(path: Path, base: int, extents=None, geometry=None, vocab: int = VOCAB) -> None:
    sectors = geometry_sectors(geometry)
    base_max = 0xffffffff - sectors + 1
    if not BASE_MIN <= base <= base_max:
        raise ValueError(f'bank base must be in {BASE_MIN}..{base_max}')
    s = path.read_text()
    if geometry is not None:
        # Configure BOTH preprocessor branches, so the guest and host cannot
        # silently select different row counts/packing with a legacy flag.
        old = ('X5R_ROWS_O2 = 1179648, X5R_ROWS_O3 = 1966080, X5R_PER_SECTOR = 15, X5R_ENTRY_STRIDE = 34,',
               'X5R_ROWS_O2 = 98317, X5R_ROWS_O3 = 163841, X5R_PER_SECTOR = 4, X5R_ENTRY_STRIDE = 128,')
        new = f"X5R_ROWS_O2 = {geometry['rows'][0]}, X5R_ROWS_O3 = {geometry['rows'][4]}, X5R_PER_SECTOR = 15, X5R_ENTRY_STRIDE = 34,"
        for item in old:
            if s.count(item) != 1: raise ValueError('SOL11 geometry source drift')
            s = s.replace(item, new)
        old_div = '(X5R_ROWS_O2 + 3) / 4, X5R_SECTORS_O3 = (X5R_ROWS_O3 + 3) / 4,'
        new_div = '(X5R_ROWS_O2 + 14) / 15, X5R_SECTORS_O3 = (X5R_ROWS_O3 + 14) / 15,'
        if s.count(old_div) != 1: raise ValueError('SOL11 sector divisor source drift')
        s = s.replace(old_div, new_div)
        anchor = 'static inline void x5r_decode_row(const uint8_t *entry128, float *out64, unsigned *rewritten) {'
        replacement = r'''/* Exact IEEE-754 binary16 conversion, including signed zero, subnormals,
 * infinities and NaNs. Shared by the staged guest and CPU oracle. */
static inline float g3_exact_fp16(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 31u, mant = h & 1023u, bits;
    if (exp == 0u) {
        if (!mant) bits = sign;
        else {
            int e = -14;
            while (!(mant & 1024u)) { mant <<= 1; --e; }
            bits = sign | ((uint32_t)(e + 127) << 23) | ((mant & 1023u) << 13);
        }
    } else if (exp == 31u) bits = sign | 0x7f800000u | (mant << 13);
    else bits = sign | ((exp + 112u) << 23) | (mant << 13);
    float f; memcpy(&f, &bits, sizeof f); return f;
}
''' + anchor
        if s.count(anchor) != 1: raise ValueError('SOL11 row decoder source drift')
        s = s.replace(anchor, replacement)
        old_scale = '    uint16_t h = x5r_sanitize_scale((uint16_t)(((unsigned)entry128[32] << 8) | entry128[33]), rewritten);\n    float sc = x5e_fp16_to_f32(h);'
        new_scale = '    (void)rewritten;\n    uint16_t h = (uint16_t)(((unsigned)entry128[32] << 8) | entry128[33]);\n    float sc = g3_exact_fp16(h);'
        if s.count(old_scale) != 1: raise ValueError('SOL11 scale decoder source drift')
        s = s.replace(old_scale, new_scale)
    old = 'X5R_SENTINEL = 8192, X5R_BASE_LBA = 8192,'
    new = f'X5R_SENTINEL = {vocab}, X5R_BASE_LBA = {base}u,'
    if s.count(old) != 2:
        raise ValueError(f'{path}: SOL11 layout source drift or already configured')
    s = s.replace(old, new).replace('absent context = E_VOCAB = 8192',
                                    f'absent context = E_VOCAB = {vocab} (G3 overlay)')
    if extents is not None:
        extents = validate_extents(extents, sectors)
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
