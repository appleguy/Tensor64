"""Read experimental L9RAW lines, without claiming identity or chronology proof."""
import re
import raw_records

HEADER = re.compile(r'L9PART,experimental=1,main=(\d+),main_lost=(\d+),irq=(\d+),irq_lost=(\d+)')
IDENT = re.compile(r'L9IDENT,id=([0-9a-f]{64}),arm=([AB]),mode=(null|stamp)')
ROW = re.compile(r'L9RAW,part=([01]),i=(\d+),([0-9a-f]{64})')


def decode(text, arm, expected_id=None, mode=None):
    if expected_id is not None:
        matches = IDENT.findall(text)
        if len(matches) != 1 or matches[0] != (expected_id, arm, mode):
            raise ValueError('build identity mismatch')
    headers = HEADER.findall(text)
    if len(headers) != 1:
        raise ValueError('missing or repeated experimental header')
    main, mlost, irq, ilost = map(int, headers[0])
    counts = (main, irq)
    if mlost or ilost:
        raise ValueError('producer overflow')
    rows = [[], []]
    for line in text.splitlines():
        if not line.startswith('L9RAW,'):
            continue
        match = ROW.fullmatch(line)
        if not match:
            raise ValueError('malformed raw record')
        part, index = map(int, match.group(1, 2))
        if index != len(rows[part]):
            raise ValueError('duplicate or missing record')
        rows[part].append(bytes.fromhex(match.group(3)))
    if tuple(map(len, rows)) != counts:
        raise ValueError('record count mismatch')
    return {name: raw_records.decode(b''.join(rows[i]), name, arm, 0)
            for i, name in enumerate(('main', 'irq'))}
