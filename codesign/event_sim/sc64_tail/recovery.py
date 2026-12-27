"""Verify stock reads and explicit rearming after interrupted simulated CMD18s."""
import json
import sys

if __package__:
    from .continuation import check, directed
else:
    from continuation import check, directed


def verify(lines):
    labels = ("reset", "nmi", "lock", "held_reset")
    records = [line.strip().split(",") for line in lines if line.startswith(("SAFE_", "FOLLOW_JOIN,"))]
    check([row for row in records if row[0].startswith("SAFE_")][-1:] == [["SAFE_CLEAN", "64"]],
          "incomplete recovery sweep")
    events = iter(records)

    def next_record():
        row = next(events, [])
        joins = []
        while row and row[0] == "FOLLOW_JOIN":
            joins.append(int(row[1]))
            row = next(events, [])
        return row, joins

    cases = []
    for i in range(64):
        clear, before = next_record()
        rearm, after = next_record()
        mode, delay = (14 if i & 16 else 6), i//4 % 4 * 5
        # A reset can beat retirement of the current descriptor, but the
        # following descriptor must never retire on behalf of the old list.
        check(before in ([], [1]) and after == [1, 2], f"unexpected continuation at {i}")
        check(clear == ["SAFE_CLEAR", str(i), str(i % 4), str(mode), str(delay),
                        str(len(before)), "1", "0", "0", "1"], f"incomplete disarm at {i}")
        # One ordinary CMD17, then a freshly armed CMD18 and its stop.
        check(rearm == ["SAFE_REARM", str(i), "3", str(0x80030003), "2"],
              f"missing stock read or incorrect explicit rearm at {i}")
        cases.append(dict(index=i, trigger=labels[i % 4], mode=mode, delay_clocks=delay,
                          gap_clocks=0 if i & 32 else 4, bootloader_read=i % 4 == 1,
                          retired=len(before)))
    check(next_record() == (["SAFE_CLEAN", "64"], []), "incorrect end of sweep")
    return dict(cases=cases, metrics=dict(stock_reads=len(cases), rearms=len(cases),
                                         bootloader_reads=sum(c["bootloader_read"] for c in cases),
                                         before_retirement=sum(c["retired"] == 0 for c in cases),
                                         **{k: sum(c["trigger"] == k for c in cases) for k in labels}))


if __name__ == "__main__":
    lines = sys.stdin.read().splitlines()
    result = verify(lines[:lines.index("SAFE_CLEAN,64")+1])
    result["metrics"].update(directed(lines))
    print(json.dumps(result, indent=2))
