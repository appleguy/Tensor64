"""Run matched C readers with captured b18 demand and checked solver placements."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import build
from live_slots_receipt import decode_wave
from mixed_build import deployed_lookup
from multi_resident_build import from_producer, geometry, variant
from resident_frequency_build import check_lookup, configure, edit, frequency

HERE = Path(__file__).resolve().parent


def feed(routes, score):
    observed = json.loads(routes.read_text())
    capture = json.loads(score.read_text())["captures"]["staged-resident-frequency"]["result"]
    phases = capture["phases"][1:]
    data = [[[] for _ in range(12)] for _ in range(4)]
    for row in observed["positions"]:
        data[row["phase"]-1][row["layer"]].append(row)
    for i, phase in enumerate(phases):
        for layer, mask in enumerate(phase["resident_expert"]["used"]):
            rows = sorted(data[i][layer], key=lambda row: row["position"])
            if i < 2:
                demand = [row["ids"] for row in rows]
                assert set(e for route in demand for e in route) == {
                    e for e in range(24) if mask & (1 << e)}
                assert len(demand) == (23 if i == 0 and layer < 11 else 1)
            else:
                # Later decode masks are real; sorted rank is only a host input
                # representation. This test measures traffic, with no logits.
                demand = [[e for e in range(24) if mask & (1 << e)]]
                assert len(demand[0]) == 4
            data[i][layer] = demand
    counts = ",".join("{" + ",".join(str(len(w)) for w in phase) + "}" for phase in data)
    cases = ",".join("{" + ",".join("{" + ",".join("{" + ",".join(map(str, row)) + "}"
                                                 for row in wave) + "}" for wave in phase) + "}"
                     for phase in data)
    return phases, (f"static const uint8_t trace_count[4][12]={{{counts}}};\n"
                    f"static const uint8_t trace_route[4][12][23][4]={{{cases}}};\n")


def register_mock(controller):
    mock = (build.CORE / "test_v8_image_c.c").read_text().split("static void transfer(", 1)[0]
    mock = mock.replace("#ifdef V8C_ENABLE_PACKED", "#if 0")
    mock = edit(mock, "static struct v8_image_c ctx;",
                "static struct v8_image_c controller;\n#define ctx controller")
    mock = edit(mock, "static uint8_t out[70000];", """void *tbmd_packet(void) { return decoder; }
static uint32_t expected_lba, sd_bytes, pi_bytes;
static uint32_t staged_lba[0x4000000/512];
static bool traced[0x4000000/512], trace_gate, inject_pi;
static unsigned index_of(unsigned address)
{
    assert(address>=0x10000000 && address<0x14000000 && !(address&511));
    return (address-0x10000000)/512;
}""")
    mock = edit(mock, "default: assert(a==V8C_CART-4 || a==V8C_CART+sizeof landing); return 0xa55a;",
                "default: return a ^ 0xa55a;")
    mock = edit(mock, "assert(lock && arg0==V8C_CART && v8c_admitted(sector,arg1));", """assert(lock && sector==expected_lba && v8c_admitted(sector,arg1));
            staged_lba[index_of(arg0)]=sector;
            sd_bytes+=arg1*512u;""")
    mock = edit(mock, "n==staged*512 && !clean", "(!staged || n==staged*512) && !clean")
    mock = edit(mock, "src==V8C_CART && v8c_landing(p,n) && n==staged*512",
                "v8c_landing(p,n) && (!staged || n==staged*512)")
    mock = edit(mock, "for (unsigned i=0;i<n;i++) ((uint8_t *)p)[i]=pattern((sector-V8C_FIRST)*512+i);", """unsigned idx=index_of(src);
    assert(staged_lba[idx]==expected_lba);
    ((uint8_t *)p)[127]=pattern((expected_lba-V8C_FIRST)*512+127);
    pi_bytes+=n;
    if (trace_gate && src!=V8C_CART && !traced[idx]) {
        printf("ADDR,%u,%08x\\n",(unsigned)expected_lba,src);
        traced[idx]=true;
    }
#ifdef MULTI
    if (inject_pi && mr_wave.next%28==27 && src!=V8C_CART) fault=PI_ERROR;
#endif""")
    return mock.replace('#include "v8_image_c.h"', "#define V8C_ENABLE_PACKED\n" + controller)


def run(source, *, lookup, inputs, multi):
    controller = source[source.index("#ifndef T64_V8_IMAGE_C_H"):source.index(
        "#ifdef TB_PACKED_EXECUTOR", source.index("static inline int v8_image_c_finish("))]
    marker = "static inline void mr_choose(" if multi else "/* Each layer has exactly four candidates"
    # The current producer include deliberately uses only the already defined stdint types.
    wrapper = source[source.index(marker):source.index("#ifndef TB_PACKED_KERNELS_H",
                     source.index("extern enum v8x_result __real_v8x_execute("))]
    test = ("#define MULTI\n" if multi else "") + register_mock(controller)
    test += '\n#undef ctx\n#include "v8_live_bind.h"\n' + lookup + inputs
    test += """
static uint32_t mock_sp=1;
#define SP_STATUS (&mock_sp)
#define SP_STATUS_HALTED 1u
#define SP_STATUS_DMA_BUSY 2u
#define SP_STATUS_DMA_FULL 4u
#define debugf printf
static struct {unsigned calls,batches;} current;
""" + wrapper + (HERE / "multi_resident_host.inc").read_text()
    with tempfile.TemporaryDirectory(prefix="multi-resident-", dir="/Volumes/sNVM/agent-work") as folder:
        exe = str(Path(folder) / "reader")
        subprocess.run(["cc", "-O2", "-std=gnu11", "-Wall", "-Wextra", "-Werror",
                        "-Wno-unused-function", "-Wno-unused-variable",
                        "-Dv8x_execute=__real_v8x_execute", "-I", str(build.CORE),
                        str(build.CORE / "v8_executor.c"), str(build.CORE / "v8_live_bind.c"),
                        "-x", "c", "-", "-o", exe], input=test, text=True, check=True)
        return subprocess.check_output([exe], text=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("routes", type=Path)
    parser.add_argument("score", type=Path)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--producer-evidence", type=Path, required=True)
    args = parser.parse_args()
    configure("all")
    check_lookup()
    phases, inputs = feed(args.routes, args.score)
    lookup = deployed_lookup()
    native = build.HERE / "native.c"
    source = build.source(native)
    policy = args.policy.read_text()
    evidence = json.loads(args.producer_evidence.read_text())
    layout, alternate = from_producer(evidence), from_producer(evidence, alternate=True)
    assert geometry() == layout
    assert geometry(extra_exclusions=alternate["exclusions"][len(layout["exclusions"]):]) == alternate
    wrong = dict(evidence, layout=dict(evidence["layout"]))
    first = next(iter(wrong["layout"]))
    wrong["layout"][first] += 1
    try:
        from_producer(wrong)
    except ValueError:
        pass
    else:
        raise AssertionError("misaligned solver address accepted")
    assert layout["assignments"] != alternate["assignments"]
    production = subprocess.check_output([sys.executable, "-B", str(HERE / "multi_resident_build.py"),
                                          "emit", "--policy", str(args.policy), "--producer-evidence",
                                          str(args.producer_evidence)], text=True)
    assert production == variant(native, source, layout=layout, policy=policy)
    args = dict(lookup=lookup, inputs=inputs)
    baseline = run(frequency(native, source), multi=False, **args)
    candidate = run(production, multi=True, **args)
    changed = run(variant(native, source, layout=alternate, policy=policy), multi=True, **args)
    fixed = run(variant(native, source, layout=layout, policy=policy, pinned=True), multi=True, **args)
    rows = lambda log, prefix: [line for line in log.splitlines() if line.startswith(prefix)]
    assert rows(candidate, "IO,") == rows(changed, "IO,")
    assert rows(candidate, "TBLS,WAVE,") == rows(changed, "TBLS,WAVE,")
    old, new = rows(candidate, "ADDR,"), rows(changed, "ADDR,")
    assert len(old) == len(new) and old != new
    for a, b in zip(old, new, strict=True):
        assert a.split(",")[1] == b.split(",")[1]
        if a != b:
            print(f"Changed solver placement in staged/PI source: {a} -> {b}")
            break
    totals = [0, 0, 0]
    for base, trial, pinned, physical in zip(rows(baseline, "IO,"), rows(candidate, "IO,"),
                                              rows(fixed, "IO,"), phases, strict=True):
        i, sd, sb, pi, pb, fills, fb, hits, hb = map(int, base.split(",")[1:])
        j, msd, msb, mpi, mpb, mf, mfb, mh, mhb = map(int, trial.split(",")[1:])
        k, fsd, fsb, fpi, fpb, ff, ffb, fh, fhb = map(int, pinned.split(",")[1:])
        assert (i, pi, pb) == (j, mpi, mpb) == (k, fpi, fpb)
        if i == 1:
            assert trial == pinned
        else:
            assert ff == ffb == 0
        evidence = physical["resident_expert"]
        assert (fills, fb, hits, hb) == tuple(evidence[k] for k in
                                             ("fills", "fill_bytes", "hits", "hit_bytes"))
        assert (sd, sb) == (evidence["fills"]+evidence["bypass"],
                            evidence["fill_bytes"]+evidence["bypass_bytes"])
        full = (physical["sd_calls"] + msd - sd, physical["sd_bytes"] + msb - sb)
        fixed_full = (physical["sd_calls"] + fsd - sd, physical["sd_bytes"] + fsb - sb)
        totals[0] += physical["sd_bytes"]
        totals[1] += full[1]
        totals[2] += fixed_full[1]
        print(f"phase {i}: expert SD {sd}/{sb} -> {msd}/{msb}, PI {pi}/{pb}, "
              f"TBLS fill {mf}/{mfb}, reuse {mh}/{mhb}; "
              f"whole-path SD {physical['sd_calls']}/{physical['sd_bytes']} -> {full[0]}/{full[1]}; "
              f"TBLF {fixed_full[0]}/{fixed_full[1]}, reuse {fh}/{fhb}")
    prior = [[24]*4 for _ in range(12)]
    dynamic_rows = rows(candidate, "TBLS,WAVE,")
    fixed_rows = rows(fixed, "TBLF,WAVE,")
    assert len(dynamic_rows) == len(fixed_rows) == 48
    assert all(a[5:] == b[5:] for a, b in zip(dynamic_rows[:12], fixed_rows[:12], strict=True))
    for n, line in enumerate(dynamic_rows):
        phase, layer = divmod(n, 12)
        prior[layer] = decode_wave(line, phase+1, layer, prior[layer])["next"]
    for line in fixed_rows[12:]:
        fields = dict(part.split("=") for part in line.split(",")[2:])
        assert fields["prior"] == fields["next"]
    print(f"Charged prefill+decode SD B TBRF/TBLS/TBLF: {totals[0]}/{totals[1]}/{totals[2]}")
    print("\n".join(dynamic_rows + fixed_rows + rows(candidate, "Retained")))


if __name__ == "__main__":
    main()

# Author · packed-lowering · Codex GPT-6 · 01a2c091-1523-7861-bdc8-8104ecd2c174 · trial-r79
