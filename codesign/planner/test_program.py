"""The C expansion must equal the Python one, line by line, and both must be safe in the only sense that counts have: no page or landing is refilled before its last reader"""
import pathlib, random, subprocess, sys
import pytest
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from codesign.planner import program

DRIVE = r"""
#include <stdio.h>
#include "table.h"
#include "plan_expand.h"
static struct plan_state p; static struct plan_read r; static struct plan_move m;
static void out(void) { printf("m %u %u %u %u %u\n",m.source,m.to,m.bytes,m.sd,m.need); }
int main(void) {
    unsigned n,rank,unit,warm; plan_begin(&p);
    for (unsigned s=0;s<plan_steps;s++) {
        if (plan_step[s][1]) {
            if (!plan_step[s][0] || plan_step[s][0]>=0x80000000u) continue;
            if (!plan_move(&p,plan_step[s][0],plan_step[s][1],0,&m)) return 1;
            out(); continue;
        }
        if (scanf("%u",&n)!=1) return 2;
        while (n--) {
            if (scanf("%u%u%u",&rank,&unit,&warm)!=3) return 2;
            plan_unit(&p,plan_step[s][2],rank,unit,warm);
            for (int k;(k=plan_band(&p,&r,&m));) {
                if (k<0) return 3;
                if (r.bytes) printf("r %u %u %u %u\n",r.lba,r.bytes,r.to,r.after);
                out();
            }
        }
    }
    return 0;
}
"""


def compiled(table, folder):
    (folder / "table.h").write_text(program.header(table)); (folder / "drive.c").write_text(DRIVE)
    subprocess.run(["cc", "-std=c11", "-O1", "-Wall", "-Wextra", "-Werror", "-Wno-unused-function", "-fsanitize=undefined,address", f"-I{folder}", f"-I{HERE}", str(folder / "drive.c"), "-o", str(folder / "drive")], check=True)

    def run(route):
        text = "\n".join(f"{len(w)} " + " ".join(f"{a} {b} {int(c)}" for a, b, c in w) for w in route)
        got = subprocess.run([str(folder / "drive")], input=text, text=True, capture_output=True); assert not got.returncode, (got.returncode, got.stderr[:500])
        rows = [x.split() for x in got.stdout.splitlines()]
        return [tuple(map(int, x[1:])) for x in rows if x[0] == "r"], [tuple(map(int, x[1:])) for x in rows if x[0] == "m"]
    return run


def same(table, route, run):
    x = program.expand(table, route); reads, moves = run(route)
    assert reads == [(r["lba"], r["bytes"], r["to"], r["after"]) for r in x["reads"]]
    assert moves == [(t["source"], t["to"], t["bytes"], t["sd"], t["need"]) for t in x["transfers"]]
    return x


def safe(x):
    """walk the counts: refilled bytes must wait for every earlier reader"""
    lay = []
    for k, t in enumerate(x["transfers"]):
        for a, z, j in lay:
            if a < t["to"] + t["bytes"] and t["to"] < a + z: assert t["need"] >= j + 1
        lay = [(a, z, j) for a, z, j in lay if not (a < t["to"] + t["bytes"] and t["to"] < a + z)] + [(t["to"], t["bytes"], k)]
    page = {}; reader = {}
    for k, t in enumerate(x["transfers"]):
        if t["sd"]: reader.setdefault(t["sd"] - 1, []).append(k)
    for i, r in enumerate(x["reads"]):
        if r["to"] in page: assert r["after"] >= page[r["to"]] + 1
        page[r["to"]] = max(reader[i])


def made_up(seed):
    q = random.Random(seed); size = [4096] * 5 + [2560] * 3; units = 6; at = 0x10000200; waves = []
    for w in range(3):
        homes = []
        for r in range(units): keep = q.choice([0, 1, 3, 5, 8]); homes.append([at if keep else 0, keep]); at += sum(size[:keep]) + 512
        waves.append(dict(bands=size if w else [4096] * 5 + [1536] * 3, first_lba=1000 + w * 9000, unit_step=sum(size if w else [4096] * 5 + [1536] * 3), homes=homes))
    steps = []
    for w in range(3):
        for _ in range(4): steps.append(dict(space="ram", address=0x80100000, bytes=4096, lba=5) if q.random() < .3 else dict(space="cart", address=at, bytes=q.choice([4096, 8192, 1536]), lba=7)); at += 8704
        steps.append(dict(wave=w))
    return dict(landings=[[0x80200000, 8192], [0x80300000, 8192]], pages=[at + k * 16896 for k in range(q.choice([1, 2, 4]))], page_bytes=16384, join=4, steps=steps, waves=waves), units


@pytest.mark.parametrize("seed", range(4))
def test_c_equals_python(tmp_path, seed):
    table, units = made_up(seed); run = compiled(table, tmp_path); q = random.Random(seed)
    for _ in range(25):
        route = []
        for w in range(3): rank = q.sample(range(units), units); route.append([(rank[u], u, q.random() < .8) for u in sorted(q.sample(range(units), q.randint(1, units)))])
        safe(same(table, route, run))


def test_safe_notices_a_bad_plan():
    table, units = made_up(1); route = [[(u, u, False) for u in range(units)]] * 3; x = program.expand(table, route); safe(x)
    k = next(k for k, t in enumerate(x["transfers"]) if t["need"]); x["transfers"][k]["need"] -= 1
    with pytest.raises(AssertionError): safe(x)
