"""Validate the V6QTS matrix with V6QT's unchanged geometry and ownership checks."""
import argparse
import json
from pathlib import Path

from emit import ARMS, CASES, DIAG, IMPLS, TRAIN, TRAIN_PIN, once, pinned


def parser():
    src = pinned(TRAIN, TRAIN_PIN, "check_receipt.py")
    src = src[:src.index('if __name__=="__main__":')]
    src = once(src, 'ARMS = "lttltlltlt"', f'ARMS, IMPLS = {ARMS!r}, {IMPLS!r}')
    src = once(src, 'for i, arm in enumerate(ARMS):',
               'for i, (arm, impl) in enumerate(zip(ARMS, IMPLS)):')
    src = once(src, 'arm=arm,diag=int(i>=8)', f'arm=arm,impl=impl,diag=int(i>={DIAG})')
    src = once(src, 'arm=arm,total=end,diag=i>=8', f'arm=arm,impl=impl,total=end,diag=i>={DIAG}')
    src = once(src, 'if i>=8:', f'if i>={DIAG}:')
    src = src.replace('V6QT,', 'V6QTS,').replace('build="v6qt28"', 'build="v6qts28"')
    src = src.replace('cases=10', f'cases={CASES}').replace('diag_first=8', f'impls=IMPLS,diag_first={DIAG}')
    mark = '                values.append(work)'
    src = once(src, mark, mark + """
                if arm=="l" and b in (16,18):
                    next_parts = [entry for entry in diagnostics if entry["band"]==b+1]
                    hit = next_parts[1]["opened"] < hi
                    if n(case,"v1_hit" if b==16 else "v3_hit")!=hit:
                        raise ValueError("checkpoint result disagrees with second LEN placement")
""")
    old = src.index('    return dict(mode=mode,rows=122')
    src = src[:old] + """
    paired = {arm: [] for arm in "lt"}
    for first, second in zip(cases[:16:2], cases[1:16:2]):
        assert first["arm"] == second["arm"] and first["impl"] != second["impl"]
        stock, scheduled = (first, second) if first["impl"] == "b" else (second, first)
        paired[stock["arm"]].append(scheduled["total"] - stock["total"])
    return dict(mode=mode, rows=4+3*len(cases)+44*sum(c["diag"] for c in cases),
                cases=cases, paired_scheduled_minus_stock=paired)
"""
    namespace = {}
    exec(compile(src, str(TRAIN / "check_receipt.py"), "exec"), namespace)
    return namespace["parse"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("receipt", type=Path)
    cli.add_argument("--mode", default="fallback", choices=("fallback", "image_c"))
    args = cli.parse_args()
    print(json.dumps(parser()(args.receipt.read_text().splitlines(), args.mode), indent=2))
