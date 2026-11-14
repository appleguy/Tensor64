"""Read experimental L9RAW lines, without claiming identity or chronology proof."""
import re
import raw_records

HEADER = re.compile(r'L9PART,experimental=1,(clock=epoch,)?main=(\d+),main_lost=(\d+),irq=(\d+),irq_lost=(\d+)')
ANCHOR = re.compile(r'L9ANCH,i=(\d+),hi=([0-9a-f]{8}),lo=([0-9a-f]{8})')
IDENT = re.compile(r'L9IDENT,id=([0-9a-f]{64}),arm=([AB]),mode=(null|stamp)')
ROW = re.compile(r'L9RAW,part=([01]),i=(\d+),([0-9a-f]{64})')


def decode(text, arm, expected_id=None, mode=None, require_chronology=False):
    # An independent bound on missed CP0 wraps has not been established.
    # Decoding is diagnostic only; never accept timing as certified.
    if require_chronology:
        raise ValueError('CP0 epoch sampling gap not certified')
    if expected_id is not None:
        matches = IDENT.findall(text)
        if len(matches) != 1 or matches[0] != (expected_id, arm, mode):
            raise ValueError('build identity mismatch')
    headers = [line for line in text.splitlines() if line.startswith('L9PART,')]
    if len(headers) != 1 or not HEADER.fullmatch(headers[0]):
        raise ValueError('malformed, missing or repeated experimental header')
    clock_tag, *numbers = HEADER.fullmatch(headers[0]).groups()
    clock = 'epoch' if clock_tag else 'legacy'
    main, mlost, irq, ilost = map(int, numbers)
    anchors = []
    if clock == 'epoch':
        identities = IDENT.findall(text)
        if len(identities) != 1 or identities[0][1] != arm:
            raise ValueError('missing or inconsistent epoch identity')
        actual_mode = identities[0][2]
        if mode is not None and actual_mode != mode:
            raise ValueError('mode mismatch')
        for line in text.splitlines():
            if not line.startswith('L9ANCH,'):
                continue
            match = ANCHOR.fullmatch(line)
            if not match or int(match[1]) != len(anchors):
                raise ValueError('malformed, duplicate or missing anchor')
            anchors.append((int(match[2], 16) << 32) | int(match[3], 16))
        if len(anchors) != 128:
            raise ValueError('anchor count')
        if actual_mode == 'null' and any(anchors):
            raise ValueError('null anchors not zero')
        if actual_mode == 'stamp' and any(b <= a or b - a >= 1 << 31 for a, b in zip(anchors, anchors[1:])):
            raise ValueError('ambiguous anchor chronology')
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
    result = {name: raw_records.decode(b''.join(rows[i]), name, arm, 0, clock)
              for i, name in enumerate(('main', 'irq'))}
    if clock == 'epoch':
        result.update(anchors=anchors, epoch_unverified=True)
        if actual_mode == 'null' and any(any(row[field] for field in ('epoch_tick', 'pi_status', 'sp_status', 'irq_status'))
                                         for part in ('main', 'irq') for row in result[part]):
            raise ValueError('null samples not zero')
    return result
