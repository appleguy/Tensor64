"""Write kernel library programs as a console probe bundle, with the event times as the frozen prediction.

    python3 probe_list.py FOLDER

Same files as a captured bundle (probe-jobs.json, probe-jobs.bin), so the console probe and event_run.bundle both read it.
"""
import json
from pathlib import Path
import struct
import sys

from event_run import bundle
import record

WANTED = {  # Program: DMEM words that hold RDRAM addresses, so the probe may move its buffers.
    "q8 tile 8x256": (),
    "q8 band 64x384, whole-number scales": (0xfc0, 0xfc4, 0xfc8),
    "q8 band 64x512, whole-number scales": (0xfc0, 0xfc4, 0xfc8),
    "q8 band 64x768, whole-number scales": (0xfc0, 0xfc4, 0xfc8),
    "q8 band 64x512, half-float scales": (0xfc0, 0xfc4, 0xfc8),
    "q8 word scan 128x512, no exact sums": (0xf80, 0xf8c, 0xf90),
    "q8 word scan 2x512, 2 exact sums": (0xf80, 0xf8c, 0xf90),
}


def write(programs, pointers, predicted, folder):
    blob, pages, jobs, placed = bytearray(), [], [], {}

    def span(data):
        data = bytes(data)
        if data not in placed:  # Equal bytes are stored once.
            blob.extend(bytes(-len(blob) % 8))
            placed[data] = len(blob)
            blob.extend(data)
        return dict(offset=placed[data], bytes=len(data))
    seen = {}
    for program in programs:
        code = program.imem.ljust(4096, b"\0")
        if code not in seen:
            seen[code] = len(pages)
            pages.append(span(code))
        job = dict(id=program.name, pc=program.pc, imem=seen[code], dmem=span(program.dmem.ljust(4096, b"\0")),
                   inputs=[dict(span(data), address=address) for address, data in program.inputs],
                   outputs=[dict(span(data), address=address, device=place) for place, address, data in program.outputs])
        job["relocations"] = []
        for offset in pointers[program.name]:
            value = struct.unpack_from(">I", program.dmem, offset)[0]
            spans = [[kind, i] for kind in ("inputs", "outputs") for i, row in enumerate(job[kind])
                     if row.get("device") != "dmem" and row["address"] == value]
            if not spans:
                raise ValueError(f"{program.name}: word {offset:#x} points at no buffer")
            job["relocations"].append(dict(dmem_offset=offset, value=value, spans=spans))
        job.update(status_at_launch=program.status, status_write=program.command, forecast_us=predicted[program.name])
        jobs.append(job)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "probe-jobs.bin").write_bytes(blob)
    (folder / "probe-jobs.json").write_text(json.dumps(dict(schema=9, source="codesign/kernels/probe_list.py", imem_pages=pages, jobs=jobs), indent=1) + "\n")


def main():
    code = record.assemble(record.TENSOR64 / "repo/benchmarks/n64/v6_value_rsp/rsp.S", "T64_Q8_RUNTIME_GROUPS=1")
    made = [record.q8_tile(code, 8), *record.q8_bands(bundle(record.CAPTURED)), *record.word_scan()]
    programs = [program for program in made if program.name in WANTED]
    costs = json.loads((record.HERE / "costs.json").read_text())
    write(programs, WANTED, {name: costs[name]["event"]["us"] for name in WANTED}, sys.argv[1])
    back = {program.name: program for program in bundle(sys.argv[1])}
    for program in programs:
        other = back[program.name]
        same = (other.dmem == program.dmem and other.inputs == program.inputs and other.outputs == program.outputs
                and other.imem == program.imem.ljust(4096, b"\0"))
        if not same:
            raise RuntimeError(f"{program.name}: changed on the way through the files")
        print(f'{program.name:40} {costs[program.name]["event"]["us"]:9.3f} us')


if __name__ == "__main__":
    main()
