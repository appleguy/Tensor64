"""Assemble and replay the serialized and buffered kernel pairs."""

import argparse
import csv
import json
from pathlib import Path
import shlex
import sys

import event_run
import probe_list

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "rspl"))
import check_attention as attention
from tooling import REMOTE, assemble, compile_rs


def attention_jobs(model, folder):
    shape = attention.Shape.read(model)
    context = json.loads(model.read_text())["geometry"]["context_length"]
    source = attention.HERE / "attention_score.rspl"
    unrolled = attention.unrolled_rspl(shape.dim, source, folder)
    body = attention.rspl_body(compile_rs(unrolled, "attention-native", reorder=True, folder=folder))
    oracle = HERE / "attention" / "check.c" if shape.dim == 64 and shape.queries <= 4 else None
    cases = attention.score_cases(shape, oracle, folder)
    cases[str(context)] = attention.extreme(shape, context)
    for order, driver in (("base", attention.driver), ("buffered", attention.buffered_driver)):
        name = f"attention-{order}"
        listing = driver(shape, body)
        code = assemble(listing)
        (folder / f"{name}.S").write_text(listing)
        (folder / f"{name}.bin").write_bytes(code)
        for case, data in cases.items():
            yield attention.fixture(f"{name}/{case}", shape, code, *data)


def scan_jobs(model, folder):
    from two_step import buffered, kernel

    width = json.loads(model.read_text())["geometry"]["width"]
    solved = kernel.loop()
    for cols in sorted({256, width, 768}):
        shape = kernel.shape(cols)
        for order, driver in (("base", kernel.program), ("buffered", buffered.program)):
            name = f"scan-{order}"
            listing = driver(shape, solved)
            code = assemble(listing)
            (folder / f"{name}-{cols}.S").write_text(listing)
            (folder / f"{name}-{cols}.bin").write_bytes(code)
            blocks = (1, 4, 8, 9, 16) if cols == width else (16,)
            for count in blocks:
                yield buffered.fixture(shape, code, blocks=count, name=f"{name}/{count * 16}x{cols}")


def replay(jobs, runner):
    event_run.SCRATCH = REMOTE + "/kernel-run.tape"
    if not runner:
        return {("idle", 64): event_run.run(jobs)}
    return {
        (bus, port): event_run.run(jobs, runner=f"env T64_DMA_BUS={bus} T64_DMA_PORT={port} {shlex.quote(runner)}")
        for bus in ("idle", "busy") for port in (64, 72)
    }


def write_results(jobs, modes, folder):
    with (folder / "timing.tsv").open("w", newline="") as stream:
        table = csv.writer(stream, delimiter="\t", lineterminator="\n")
        table.writerow(("program", "bus", "port_clocks_per_1024", "rsp_cycles", "imem_bytes",
                        "words", "wrong", "read_bytes", "write_bytes"))
        for job in jobs:
            for (bus, port), results in modes.items():
                row = results[job.name]
                transfers = row["transfers"]
                table.writerow((job.name, bus, port, round(row["us"] * 62.5, 3), len(job.imem),
                                row["words"], row["wrong"],
                                sum(t["bytes"] for t in transfers if not t["to_rdram"]),
                                sum(t["bytes"] for t in transfers if t["to_rdram"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="generated model description JSON")
    parser.add_argument("folder", type=Path, help="directory for generated images and replay evidence")
    parser.add_argument("--runner", help="remote path to a console-3b runner with T64_DMA_BUS/T64_DMA_PORT")
    parser.add_argument("--attention-only", action="store_true")
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    jobs = list(attention_jobs(args.model, args.folder))
    if not args.attention_only:
        jobs.extend(scan_jobs(args.model, args.folder))
    modes = replay(jobs, args.runner)
    write_results(jobs, modes, args.folder)
    width = json.loads(args.model.read_text())["geometry"]["width"]
    cases = {"c-128" if any(job.name.endswith("/c-128") for job in jobs) else "endpoints", f"256x{width}"}
    selected = [job for job in jobs if job.name.rsplit("/", 1)[1] in cases]
    probe_list.write(selected, {job.name: (0xff0, 0xff4) for job in selected},
                     {job.name: modes["idle", 64][job.name]["us"] for job in selected}, args.folder / "probe")


if __name__ == "__main__":
    main()
