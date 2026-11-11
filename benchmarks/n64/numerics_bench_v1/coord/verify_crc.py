"""Reject incomplete, interleaved or corrupted coordination transcripts."""
import re
import zlib


def verify_crc(raw):
    lines=raw.splitlines(keepends=True)
    idx=[i for i, line in enumerate(lines) if line.startswith((b'T64COORD,', b'T64CACHE,', b'T64IRQ,'))]
    if not idx or idx != list(range(idx[0], idx[-1]+1)):
        raise ValueError('missing or interleaved transcript')
    records=lines[idx[0]:idx[-1]+1]
    if any(not x.endswith(b'\n') or b'\r' in x for x in records):
        raise ValueError('noncanonical line ending')
    end=re.fullmatch(rb'T64COORD,DONE,errors=0,crc32=([0-9a-f]{8})\n',records[-1])
    if not end or int(end.group(1),16)!=zlib.crc32(b''.join(records[:-1])):
        raise ValueError('guest failure or transcript CRC mismatch')
