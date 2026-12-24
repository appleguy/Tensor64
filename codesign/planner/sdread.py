"""Many table reads per token from the SD card: which sectors to read together, and what the reads cost each unit. Card times come from the fit rows of
tensor64-sc64's console measurement (model.sd_us). The prices per token inside the decoder are tensor64-engram's and tensor64-speed's replay estimates
(specialists/engram/manyreads-20261224, specialists/speed/manyreads-copy-20261224); this file only adds the layout rule and the card's own limit.
    python sdread.py [sectors a token ...]"""
import random, sys
import model as M

def step(): return (M.sd_us("one_job", "queued", 16) - M.sd_us("one_job", "queued", 1)) / 15        # us per further neighbouring sector
def gap(): return int(M.sd_us("one_job", "queued", 1) / step())                                    # reading through this many unwanted sectors costs less card time than a new command
def commands(sectors, g=None, longest=128):
    """Sorted, repeats dropped, neighbours joined, gaps of up to g unwanted sectors read through: [(first sector, count)]"""
    g = gap() if g is None else g; out = []
    for s in sorted(set(sectors)):
        if out and s - (out[-1][0] + out[-1][1]) <= g and s + 1 - out[-1][0] <= longest: out[-1][1] = s + 1 - out[-1][0]
        else: out.append([s, 1])
    return [tuple(x) for x in out]
def card_ms(cmds): one = M.sd_us("batch", "queued", 63) / 63; return sum(one + (n - 1) * step() for _, n in cmds) / 1000
def copy_ms(wanted, block=8192): n = 512 * wanted; return n / block * M.pi_us("fast", block) / 1000, n / 512 * M.pi_us("boot", 512) / 1000

if __name__ == "__main__":
    print("one more sector %.1f us, one more command %.0f us: read through gaps of up to %d sectors" % (step(), M.sd_us("batch", "queued", 63) / 63, gap())); r = random.Random(1)
    print("sectors  layout              commands  card ms  copy fast / slow ms")
    for n in map(int, sys.argv[1:] or (128, 384, 512, 1024, 2048)):
        for name, s in (("random", r.sample(range(65536), n)), ("records of 4", [4 * a + i for a in r.sample(range(16384), n // 4) for i in range(4)])):
            c = commands(s); print("%7d  %-18s %9d %8.1f %8.1f / %.1f" % (n, name, len(c), card_ms(c), *copy_ms(len(set(s)))))
