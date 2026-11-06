"""CPU-only analytical checks for SCO-141; no Tensor64 imports or model execution."""
from pathlib import Path
import hashlib
import json
import math
import re

ROOT = Path(__file__).resolve().parent
report = (ROOT / "report.md").read_text()
mib = 1024**2
assert 16384 * 512 // 2 == 4 * mib
head_parameters = 128 * (512 + 16384)
assert head_parameters == 2162688
assert head_parameters / 2 / mib == 1.03125
assert 2 * 10 * 256 * 512 * 2 / mib == 5
assert 2 * 20 * 256 * 512 * 2 / mib == 10
print("PASS memory arithmetic: embeddings=4 MiB; rank128 head=1.03125 MiB; illustrative KV=5/10 MiB")

assert 100_000_000 * 32 * (2 + 2) == 12_800_000_000
assert 100_000_000 * 64 * (2 + 2) == 25_600_000_000
assert 128000 > 2**16
print("PASS target storage: k32=12.8 GB; k64=25.6 GB per 100M positions, excluding metadata; teacher IDs exceed uint16")

def hours(positions, throughput):
    return 1.25 * positions / (3600 * throughput)

assert math.isclose(hours(60_000_000, 10000), 2.0833333333333335)
assert math.isclose(hours(60_000_000, 2000), 10.416666666666666)
assert math.isclose(hours(100_000_000, 2000), 17.36111111111111)
assert math.isclose(hours(200_000_000, 200), 347.22222222222223)
print("PASS cost arithmetic: 60M student positions=2.083-10.417 h; new teacher targets=17.361-347.222 h under stated assumptions")

p = [0.50, 0.25, 0.15, 0.10]
q = [0.40, 0.30, 0.10, 0.20]
def kl(a, b):
    return sum(x * math.log(x/y) for x, y in zip(a, b))
full = kl(p, q)
bucket = kl(p[:2] + [sum(p[2:])], q[:2] + [sum(q[2:])])
tail_conditional = sum(p[2:]) * kl(
    [x/sum(p[2:]) for x in p[2:]],
    [x/sum(q[2:]) for x in q[2:]]
)
assert 0 <= bucket <= full
assert math.isclose(full, bucket + tail_conditional, rel_tol=1e-12)
print(f"PASS bucketed KL chain rule: full={full:.9f}, bucket={bucket:.9f}, omitted conditional term={tail_conditional:.9f}")

def tempered_top_probability(probs, temperature):
    powers = [x**(1/temperature) for x in probs]
    return powers[0] / sum(powers)
a, b = [0.6, 0.3, 0.1], [0.6, 0.2, 0.2]
assert a[0] == b[0] and math.isclose(sum(a[1:]), sum(b[1:]))
assert not math.isclose(tempered_top_probability(a, 2), tempered_top_probability(b, 2))
print("PASS temperature counterexample: equal T1 top probability/tail mass does not determine T2 tail")

shares = [0.1, 0.1, 0.6, 0.2]
assert math.isclose(sum(shares), 1)
assert [round(x*150) for x in shares] == [15, 15, 90, 30]
print("PASS schedule accounting: 15+15+90+30 = 150M positions")

for prefix, count in (("M", 5), ("E", 5), ("R", 4), ("J", 5)):
    found = re.findall(r"^### " + prefix + r"([0-9]+)\\.", report, re.M)
    # Literal dot matching without relying on shell escaping.
    found = [line for line in report.splitlines() if re.match(r"^### " + prefix + r"[0-9]+[.]", line)]
    assert len(found) == count, (prefix, len(found))
experiment_rows = [line for line in report.splitlines() if re.match(r"^[|] [1-8] [|]", line)]
assert len(experiment_rows) == 8
assert "UNCLEAN residual list" in report
assert all(x in report for x in ["REPORTED", "ANALYTIC", "HYPOTHESIS", "lockbox", "18:00Z"])
print("PASS report coverage: M=5, E=5, R=4, J=5; ranked experiments=8; evidence/role/cutoff labels present")
print("RESULT: 7 analytical checks passed. No model, GPU, repository, emulator or physical-console test ran.")

