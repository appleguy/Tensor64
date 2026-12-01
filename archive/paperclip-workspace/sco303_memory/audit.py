"""SCO-303 HOST analytic screen. Not a linker or runtime fit certification."""
STRICT = 7_597_480
ROM_CAP = 66_977_792
ANCHOR = 7_924_104
ENGRAM = 189_440
ROW = 272
HEAD = 1_089_792
BANK = 495_360
KV_STEP = 348_160

def scenario(context, resident, double):
    if context not in (128, 256):
        raise ValueError('unsupported context')
    return ANCHOR + ENGRAM + ROW + (context == 256)*KV_STEP + resident*HEAD - (not double)*BANK

def audit(rom_bytes, live_bytes, ring_payloads, staged_steps, accounted, evidence):
    """Require measured, complete nonnegative inputs; ring payloads are bytes/step per ring.

    live_bytes excludes journal staged/undo payload; both are reserved here.
    evidence must explicitly attest allocation lifetime, image and overhead completeness.
    """
    nums = [rom_bytes, live_bytes, staged_steps, *ring_payloads]
    if any(type(x) is not int or x < 0 for x in nums) or not ring_payloads:
        raise ValueError('missing/invalid bytes or rings')
    if set(evidence) != {'linker_image', 'live_set', 'journal_overhead', 'ring_inventory'} or not all(v is True for v in evidence.values()):
        return False
    if accounted is not True:
        return False
    journal = 2 * staged_steps * sum(ring_payloads)
    return rom_bytes <= ROM_CAP and live_bytes + journal <= STRICT

if __name__ == '__main__':
    for name, c, resident, double in [('128_stream_single',128,False,False), ('256_stream_single',256,False,False), ('256_resident_double',256,True,True)]:
        n = scenario(c,resident,double)
        print(f'{name}: {n:,} B; strict delta {n-STRICT:+,} B; ANALYTIC, NOT FIT')
    print('N4 10-layer K/V scale-bearing hypothetical: staged+copied undo = 5,440 B/step, excluding tags/metadata/alignment')
