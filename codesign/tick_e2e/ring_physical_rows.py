"""Physical ring-sweep rows (MEASURED-PHYS, rdram_ledger_v1 / t64-ring-sweep) and cost per MB freed."""
ROWS = (('current', 0, 777.544), ('split', 495_280, 894.050), ('two-slot', 1_374_640, 1109.288))


# MEASURED-PHYS sampled high-water from rdram_ledger_v1.md, final ring sweep.
# The brief's two-slot saved-byte count uses the scratch, not default, build.
SAMPLED_RDRAM = {'current': 7_581_464, 'scratch': 7_577_880,
                 'split': 7_086_184, 'two-slot': 6_203_240}
REPORTED_BASELINE = {'current': 'current', 'split': 'current', 'two-slot': 'scratch'}


def table(*, default_relative=False):
    """Keep brief rows by default; opt in to a consistent default denominator."""
    base = ROWS[0][2]
    rows = [(n, SAMPLED_RDRAM['current'] - SAMPLED_RDRAM[n] if default_relative else b, ms)
            for n, b, ms in ROWS]
    return [(n, b, ms, ms - base, (ms - base) / (b / 2**20) if b else None)
            for n, b, ms in rows]


if __name__ == '__main__':
    print('MEASURED-PHYS token totals; DIAGNOSTIC-ASSUMPTION derived deltas/slopes; sampled bytes, not ring allocation')
    reported = {n: b for n, b, _ in ROWS}
    for n, b, ms, d, per in table(default_relative=True):
        print(f'{n:9s} default_saved={b:>9d} B reported_saved={reported[n]} B vs {REPORTED_BASELINE[n]} '
              f'ms/token={ms:.3f} delta={d:+.3f} ms/MiB-freed={per if per is None else round(per, 3)}')
