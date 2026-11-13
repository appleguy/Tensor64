"""Decode the optional L9HB producer summary, not a chronology certificate."""
import re
import modular32

LINE = re.compile(r'L9HB,version=1,id=([0-9a-f]{64}),arm=([AB]),mode=(null|stamp),'
                  r'first=([0-9a-f]{8}),last=([0-9a-f]{8}),sum_hi=([0-9a-f]{8}),'
                  r'sum_lo=([0-9a-f]{8}),count=([0-9]+),tokens=([0-9]+),cases=([0-9]+),bad=([0-9]+)')


def decode(text, *, terminal_text, expected_id, arm, mode, repetitions, cases_per_repetition):
    if (not isinstance(expected_id, str) or not re.fullmatch(r'[0-9a-f]{64}', expected_id)
            or arm not in ('A', 'B') or mode not in ('null', 'stamp')
            or type(repetitions) is not int or repetitions < 1
            or type(cases_per_repetition) is not int or cases_per_repetition < 1):
        raise ValueError('missing or invalid expected identity/scope')
    lines = text.splitlines()
    rows = [(i, line) for i, line in enumerate(lines) if line.startswith('L9HB,')]
    if len(rows) != 1 or not LINE.fullmatch(rows[0][1]):
        raise ValueError('missing, duplicate or malformed heartbeat')
    _, line = rows[0]
    m = LINE.fullmatch(line)
    if m.group(1, 2, 3) != (expected_id, arm, mode):
        raise ValueError('heartbeat identity mismatch')
    # L9HB is USB debugf; X5V6_DONE is in SRAM, not the same stream.
    # Require both captures but do not infer a cross-stream ordering from them.
    if not isinstance(terminal_text, str) or terminal_text.splitlines().count('T64BENCH,X5V6_DONE,1') != 1:
        raise ValueError('missing or duplicate SRAM terminal')
    first, last, hi, lo = (int(v, 16) for v in m.group(4, 5, 6, 7))
    count, tokens, cases, bad = map(int, m.group(8, 9, 10, 11))
    expected_cases = repetitions * cases_per_repetition
    if (bad != 0 or cases != expected_cases or tokens != 255 * cases or
            count != 4 + 257 * cases or count >= modular32.MODULUS or
            tokens >= modular32.MODULUS or cases >= modular32.MODULUS):
        raise ValueError('heartbeat coverage, overflow or loss')
    total = (hi << 32) | lo
    if mode == 'null':
        if first or last or total:
            raise ValueError('null timing must be zero')
    elif not total or total > (count - 1) * (modular32.MODULUS - 1) or total % modular32.MODULUS != (last - first) % modular32.MODULUS:
        raise ValueError('inconsistent heartbeat summary')
    return dict(first=first, last=last, minimum_ticks=total, count=count, tokens=tokens,
                cases=cases, mode=mode, chronology_verified=False, physical_provenance_verified=False)
