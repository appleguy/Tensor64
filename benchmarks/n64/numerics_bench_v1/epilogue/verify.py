"""Strict checksum, numeric and Count validation; no general timing inference."""
import re
import statistics
import struct
import zlib
SCALES = (1259513, 2097152, 3212391)

def hash_words(words):
    h = 2166136261
    for word in words: h = ((h ^ (word & 0xffffffff)) * 16777619) & 0xffffffff
    return h

def f32(x): return struct.unpack('>f', struct.pack('>f', x))[0]
def bits(x): return struct.unpack('>I', struct.pack('>f', x))[0]

def expected_hashes(scale):
    dots = [(i * 21731) % 2770255 - 1386871 for i in range(128)]
    def q(d): return (-1 if d < 0 else 1) * ((abs(d * scale) + (1 << 20)) >> 21)
    fixed = list(map(q, dots))
    f = f32(f32(float(scale)) * (2 ** -31)) / 64
    return (hash_words(dots), hash_words(bits(f32(d * f)) for d in dots),
            hash_words(fixed), hash_words(bits(f32(q / 65536)) for q in fixed))

def verify(raw):
    lines = raw.splitlines(keepends=True)
    idx = [i for i, s in enumerate(lines) if s.startswith(b'T64EPI,')]
    if len(idx) != 65 or idx != list(range(idx[0], idx[0] + 65)): raise ValueError('missing/interleaved records')
    lines = lines[idx[0]:idx[-1]+1]
    if not re.fullmatch(rb'T64EPI,START,n=128,loops=64,reps=21,scales=3,usb=[01],emu=[01]\n', lines[0]): raise ValueError('invalid start')
    end = re.fullmatch(rb'T64EPI,DONE,errors=0,crc32=([0-9a-f]{8})\n', lines[-1])
    if not end or int(end[1], 16) != zlib.crc32(b''.join(lines[:-1])): raise ValueError('CRC or guest failure')
    pattern = rb'T64EPI,SAMPLE,scale=(\d+),rep=(\d+),t=(\d+):(\d+):(\d+):(\d+),h=([0-9a-f]{8}):([0-9a-f]{8}):([0-9a-f]{8}):([0-9a-f]{8})\n'
    result = {}
    for z, scale in enumerate(SCALES):
        rows=[]
        for rep, line in enumerate(lines[1+z*21:1+(z+1)*21]):
            m = re.fullmatch(pattern, line)
            if not m or int(m[1]) != scale or int(m[2]) != rep: raise ValueError('malformed sample')
            t = [int(m[i]) for i in range(3,7)]
            if any(not 0 < x < 0x40000000 for x in t) or tuple(int(m[i],16) for i in range(7,11)) != expected_hashes(scale): raise ValueError('invalid timing or arithmetic checksum')
            rows.append(t)
        result[str(scale)] = {'raw_count_ticks': rows, 'control_subtracted': {name: {'min': min(v), 'median': statistics.median(v), 'max': max(v)} for j,name in enumerate(('float','fixed','fixed_to_float'),1) for v in [[r[j]-r[0] for r in rows]]}}
    return result
