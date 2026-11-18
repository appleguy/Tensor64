"""Emit exact nominal C-planned command order for Falcon W8 Tick calibration."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from .audit_falcon_w8_read_plan import HEADER, PROGRAM, ranges
from .falcon_w8_source_tick import BANK_SHA, LBA, SECTOR, entries
from .falcon_w8_trajectory_tick import display_ranges, token_rows


def commands(lines, requests):
    """Join chunk output to ordered source reads; reject torn or shifted responses."""
    it = iter(lines)
    for read, (phase, offset, size) in enumerate(requests):
        parts = Counter()
        done = 0
        for line in it:
            mark, *values = line.split()
            if mark == "T":
                if done != size or tuple(map(int, values)) != tuple(parts[k] for k in
                        ("requests", "sectors", "direct_payload_bytes", "bounce_payload_bytes")):
                    raise ValueError("chunk stream does not reconcile with C summary")
                break
            sector, span, skip, copy, direct = map(int, values)
            if (mark != "C" or (sector, skip) != divmod(offset + done, SECTOR)
                    or not 1 <= span <= 16 or not 0 < copy <= min(size - done, span * SECTOR - skip)
                    or direct not in (0, 1) or (direct and (skip or copy != span * SECTOR or done % 16))):
                raise ValueError("invalid ordered C chunk")
            done += copy
            parts.update(requests=1, sectors=span)
            parts["direct_payload_bytes" if direct else "bounce_payload_bytes"] += copy
            yield phase, read, LBA + sector, span, skip, copy, direct
        else:
            raise ValueError("missing C summary")
    if next(it, None) is not None:
        raise ValueError("extra C chunk output")


def read_stream(bank, tokens, mode):
    tensors = entries(bank)
    matrices, prefill, embed = ranges(bank, tensors)
    # The range helper keeps directory order (head first); the ROM runs
    # embeddings, forward body, head, then reads the output piece.
    head = tensors[0].count
    for i, (token, _) in enumerate(tokens):
        emb = prefill if i == 0 else [embed(tokens[i - 1][0])]
        _, display = display_ranges(bank, token)
        yield i, mode, [
            *((0, o, n) for o, n in emb),
            *((1, o, n) for o, n in matrices[head:]),
            *((2, o, n) for o, n in matrices[:head]),
            *((3, o, n) for o, n, _ in display),
        ]


def summarize(exe, program_rows, mode, emit=None):
    data = "".join(f"{o} {n} 0 {mode}\n" for _, o, n in program_rows)
    proc = subprocess.run([str(exe), "--chunks"], input=data, text=True,
                          capture_output=True, check=True)
    digest, counts, sizes = hashlib.sha256(), {}, {}
    for phase, read, lba, n, skip, useful, direct in commands(proc.stdout.splitlines(), program_rows):
        if not mode and direct:
            raise ValueError("TestFS command incorrectly scheduled directly")
        line = f"{phase},{read},{lba},{n},{skip},{useful},{direct}\n"
        digest.update(line.encode())
        if emit:
            emit(line)
        a = counts.setdefault(phase, Counter())
        a.update(request_bytes=n * SECTOR, requests=1, payload_bytes=useful)
        a["direct_payload_bytes" if direct else "bounce_payload_bytes"] += useful
        b = sizes.setdefault(phase, Counter())
        b[f"{'direct' if direct else 'bounce'}:{n}"] += 1
    return dict(chunk_stream_sha256=digest.hexdigest(), by_phase=counts, command_sizes=sizes)


def audit(bank, oracle, trajectory, emit=None):
    tokens = token_rows(oracle)
    if (trajectory["bank_sha256"] != BANK_SHA
            or trajectory["c_oracle_sha256"] != hashlib.sha256(oracle).hexdigest()
            or len(trajectory["rows"]) != len(tokens)):
        raise ValueError("wrong trajectory reference")
    with TemporaryDirectory(prefix="falcon-w8-chunks-") as temp:
        exe = Path(temp) / "planner"
        subprocess.run(["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                        str(PROGRAM), "-o", str(exe)], check=True)
        rows = []
        digest = hashlib.sha256()
        for i, mode, data in read_stream(bank, tokens, 1):
            def append(line):
                line = f"{i},{line}"
                digest.update(line.encode())
                if emit:
                    emit(line)

            result = summarize(exe, data, mode, append)
            by_phase = result["by_phase"]
            observed = Counter()
            for k in (0, 1, 2):
                observed.update(by_phase[k])
            reference = trajectory["rows"][i]
            if (reference["index"] != i
                    or (reference["token"], reference["logits_crc"]) != tokens[i]
                    or observed != Counter(reference["compute"])
                    or by_phase[3] != Counter(reference["display"])):
                raise ValueError("ordered command stream disagrees with pinned trajectory totals")
            rows.append(dict(index=i, **result))
    return dict(bank_sha256=BANK_SHA, oracle_sha256=hashlib.sha256(oracle).hexdigest(),
                driver_sha256=hashlib.sha256(PROGRAM.read_bytes()).hexdigest(),
                planner_sha256=hashlib.sha256(HEADER.read_bytes()).hexdigest(),
                phases={"0": "embedding", "1": "forward", "2": "head", "3": "display"},
                csv_sha256=digest.hexdigest(),
                csv_schema="window,phase,read_ordinal,lba,sectors,skip_bytes,useful_bytes,direct",
                scope="ordered unpriced nominal raw requests only; no retries, startup, or timing",
                rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bank", type=Path)
    p.add_argument("oracle", type=Path)
    p.add_argument("--csv", type=Path, help="write optional ordered private CSV, refuses overwrite")
    a = p.parse_args()
    ref = json.loads(Path(__file__).with_name("falcon_w8_trajectory_tick_receipt.json").read_text())
    args = (a.bank.read_bytes(), a.oracle.read_bytes(), ref)
    if a.csv is None:
        result = audit(*args)
    else:
        with a.csv.open("x") as f:
            result = audit(*args, emit=f.write)
    print(json.dumps(result, indent=2, sort_keys=True))
