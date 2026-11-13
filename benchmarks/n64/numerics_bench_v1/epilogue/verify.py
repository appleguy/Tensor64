"""Fail-closed validation of the proposed warm head-rescale transcript."""
import re
import statistics
import struct
import zlib


def hash_words(words):
    h = 2166136261
    for word in words:
        h = ((h ^ (word & 0xffffffff)) * 16777619) & 0xffffffff
    return h


def expected_hashes():
    dots = [(i * 21731) % 2770255 - 1386871 for i in range(128)]
    # scale_q31=2**21 => exact f32 scale / 64 = 2**-16.
    fixed = dots[:]
    def floatbits(x):
        return struct.unpack('>I', struct.pack('>f', x))[0]
    return (hash_words(dots), hash_words(floatbits(d / 65536) for d in dots),
            hash_words(fixed), hash_words(floatbits(q / 65536) for q in fixed))


def verify(raw):
    lines = raw.splitlines(keepends=True)
    indexes = [i for i, s in enumerate(lines) if s.startswith(b'T64EPI,')]
    if len(indexes) != 23 or indexes != list(range(indexes[0], indexes[0] + 23)):
        raise ValueError('missing or interleaved records')
    lines = lines[indexes[0]:indexes[-1]+1]
    if not re.fullmatch(rb'T64EPI,START,n=128,loops=64,reps=21,scale=2097152,usb=[01],emu=[01]\n', lines[0]):
        raise ValueError('invalid start')
    end = re.fullmatch(rb'T64EPI,DONE,errors=0,crc32=([0-9a-f]{8})\n', lines[-1])
    if not end or int(end[1], 16) != zlib.crc32(b''.join(lines[:-1])):
        raise ValueError('CRC or guest failure')
    values = []
    pattern = rb'T64EPI,SAMPLE,rep=(\d+),t=(\d+):(\d+):(\d+):(\d+),h=([0-9a-f]{8}):([0-9a-f]{8}):([0-9a-f]{8}):([0-9a-f]{8})\n'
    expected = expected_hashes()
    for rep, line in enumerate(lines[1:-1]):
        m = re.fullmatch(pattern, line)
        if not m or int(m[1]) != rep:
            raise ValueError('malformed or unordered sample')
        t = [int(m[i]) for i in range(2, 6)]
        if any(not 0 < x < 0x40000000 for x in t) or tuple(int(m[i], 16) for i in range(6, 10)) != expected:
            raise ValueError('invalid timing or arithmetic checksum')
        values.append(t)
    return {'raw_count_ticks': values, 'control_subtracted': {
        name: {'min': min(v), 'median': statistics.median(v), 'max': max(v)}
        for j, name in enumerate(('float', 'fixed', 'fixed_to_float'), 1)
        for v in [[row[j]-row[0] for row in values]]}}
