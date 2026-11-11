"""Physical ring-sweep rows (MEASURED-PHYS, rdram_ledger_v1 / t64-ring-sweep) and cost per MB freed."""
ROWS = (('current', 0, 777.544), ('split', 495_280, 894.050), ('two-slot', 1_374_640, 1109.288))


def table():
    base = ROWS[0][2]
    return [(n, b, ms, ms - base, (ms - base) / (b / 2**20) if b else None) for n, b, ms in ROWS]


if __name__ == '__main__':
    for n, b, ms, d, per in table():
        print(f'{n:9s} saved={b:>9d} B ms/token={ms:.3f} delta={d:+.3f} ms/MiB-freed={per if per is None else round(per, 2)}')
