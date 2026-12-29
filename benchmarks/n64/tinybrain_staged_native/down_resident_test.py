"""Exercise the emitted down matrix loop and ordinary reader in a bounded host replay."""

import argparse
from pathlib import Path
import subprocess
import tempfile

import ahead_resident_test as ahead
from down_resident_build import build, configuration, variant
from resident_frequency_build import edit


MOCK = r"""
#define D 768
#define HIDDEN 512
#define KV 256
#define TILE 23
#define Q6_K 6
enum tb_pk_format { TB_PK_Q4, TB_PK_Q6_HALF, TB_PK_Q8_A12 };
struct matvec { const float *in; float *out; };
static unsigned projection_input[TILE], packed_sp;
static unsigned down_jobs;
static uint32_t fingerprint;
static bool down_fault;
static unsigned started[2], ready_at[2], project_at[2], fold_at[2], witness_lba[2];
static struct {unsigned q6_down,q4_down,down_jobs,attn,attn_jobs,drains;} measured;
static int down_type(unsigned layer) { return down_sectors(layer)==53 ? Q6_K : 4; }
static unsigned tb_pk_band_bytes(enum tb_pk_format f,unsigned cols,unsigned rows)
{ assert(cols==HIDDEN && rows==64); return f==TB_PK_Q6_HALF ? 26880u : 18944u; }
static bool tb_pk_prepare(unsigned *p,enum tb_pk_format f,const float *in,unsigned cols)
{ (void)p; (void)f; (void)in; assert(cols==HIDDEN); return true; }
static bool tb_pk_drain(unsigned *sp) { (void)sp; return mock_sp==SP_STATUS_HALTED; }
static int fail(const char *reason) { (void)reason; return -1; }

static const void *fetch_projection(unsigned layer,enum v8_role role,unsigned expert,
                                    unsigned row,unsigned n,unsigned cols,unsigned format)
{
    struct v8_band b;
    assert(n==64 && cols==HIDDEN && role==V8_DOWN && !da_landing);
    assert(!v8_lookup(layer,role,expert,row,&b) && b.format==format);
    expected_lba=V8C_PACKED_FIRST+b.sector;
    unsigned shape=b.padded_bytes==27136;
    bool witness=witness_lba[shape]==expected_lba;
    owner=7;
    int rc=v8_image_c_read_sectors(&controller,expected_lba,b.padded_bytes/512,decoder);
    owner=0;
    if (witness) {
        assert(started[shape]<=project_at[shape] && project_at[shape]<fold_at[shape]);
        assert(!sd_ready_at && ticks>=ready_at[shape] && ticks>=fold_at[shape]);
        printf("DOWN_EDGE,%u,next_lba=%u,post=%u,project=%u,fold=%u,ready=%u,read_return=%u\n",
               b.padded_bytes/512,expected_lba,started[shape],project_at[shape],
               fold_at[shape],ready_at[shape],ticks);
        witness_lba[shape]=0;
    }
    return rc ? NULL : decoder;
}

static bool tb_pk_project(unsigned *sp,const unsigned *in,const void *packet,
                          unsigned bytes,unsigned rows,float *out)
{
    (void)sp; (void)in;
    assert(da_landing && packet==decoder && tuple==V8C_BOOT && !clean && rows==64);
    assert(decoder[127]==pattern((expected_lba-V8C_FIRST)*512+127));
    unsigned shape=bytes==26880;
    if (da_pending && !started[shape]) {
        assert(issued_count==(shape ? 53 : 37) && sd_ready_at>ticks);
        started[shape]=sd_ready_at-95;
        ready_at[shape]=sd_ready_at;
        project_at[shape]=ticks;
        witness_lba[shape]=issued_sector;
    }
    mock_sp=SP_STATUS_DMA_BUSY;
    ticks+=37;
    mock_sp=SP_STATUS_HALTED;
    if (witness_lba[shape]) fold_at[shape]=ticks;
    fingerprint=fingerprint*31u+decoder[127]+expected_lba+bytes;
    ++down_jobs;
    *out=decoder[127];
    return !down_fault || !da_pending;
}
"""


def run(source, kernel, lookup, feed, tag):
    wrapper = source[source.index("static inline void mr_choose("):
                     source.index("#ifndef TB_PACKED_KERNELS_H",
                                  source.index("extern enum v8x_result __real_v8x_execute("))]
    host = ahead.host_callbacks()
    start = host.index("static bool down(")
    end = host.index("static void wave(", start)
    host = host[:start] + """
static bool down(void *ctx,const struct v8x_batch *batch)
{
    trace_gate=false;
    float out[TILE][D];
    struct matvec jobs[TILE];
    for (unsigned i=0;i<batch->count;i++) jobs[i]=(struct matvec){NULL,out[i]};
    if (project_matrix(*(unsigned *)ctx,V8_DOWN,batch->expert,jobs,batch->count,0))
        return false;
    ++downs;
    return true;
}
""" + host[end:]
    host = edit(host, "    aa_report(4);", r"""    aa_report(4);
    da_report(4);
    printf("OUTPUT,%u,%u,%u,%u,%u,%08x\n",projected,measured.q4_down,measured.q6_down,
           measured.down_jobs,down_jobs,fingerprint);""")
    host = edit(host, "    if (aa_mode==1) {", "    if (da_mode==1) {")
    host = edit(host, "        inject_owner_fault=true;", "        down_fault=true;")
    host = edit(host, "mr_wave.active && aa_next_op &&\n               landing_live",
                "mr_wave.active && da_pending &&\n               da_landing")
    host = edit(host, "AHEAD retained unfinished SD and RDRAM ownership after a failed consumer",
                "DOWN retained unfinished SD and RDRAM ownership after a failed consumer")

    start = kernel.index("static int project_matrix(")
    stop = kernel.index("\nfault:", start)
    matrix = kernel[start:kernel.index("\n}", stop)+2]
    test = "#define MULTI\n" + ahead.mock_source(source)
    test += '\n#undef ctx\n#include "v8_live_bind.h"\n' + lookup + feed
    test += f'#define TAG "{tag}"\n' + """
static uint32_t mock_sp=1;
#define SP_STATUS (&mock_sp)
#define SP_STATUS_HALTED 1u
#define SP_STATUS_DMA_BUSY 2u
#define SP_STATUS_DMA_FULL 4u
#define debugf printf
static struct {unsigned calls,batches;} current;
""" + wrapper + MOCK + matrix + host
    with tempfile.TemporaryDirectory(prefix="down-resident-", dir="/Volumes/sNVM/agent-work") as folder:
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
    for name in ("policy", "template", "transport", "producer-evidence", "down-policy"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    args.down_mode = "active"
    cfg = configuration(args)
    phases, feed = ahead.feed(args.routes, args.score)
    units = (build.HERE / "native.c", build.CORE / "tinybrain.c")
    source = [build.source(unit) for unit in units]

    def arm(mode, tag):
        cfg["down_mode"] = mode
        return run(*(variant(unit, body, **cfg) for unit, body in zip(units, source)),
                   ahead.deployed_lookup(), feed, tag)

    active = arm("active", "TBDH")
    serial = arm("serial", "TBDG")
    good, fault = active.split("OUTPUT,", 1)
    result, fault = fault.split("\n", 1)
    active = good + "OUTPUT," + result + "\n"
    assert "DOWN retained unfinished SD and RDRAM ownership" in fault

    for event in ("SD", "PI", "IO", "OUTPUT"):
        assert ahead.rows(active, event) == ahead.rows(serial, event)
    fields = ("WAVE", "AHEAD", "DOWN")
    for field in fields:
        x, y = ([row[5:] for row in ahead.rows(log, tag) if f",{field}," in row]
                for log, tag in ((active, "TBDH"), (serial, "TBDG")))
        if field == "WAVE":
            assert x == y
        else:
            for aa, bb in zip(x, y, strict=True):
                a, b = (dict(item.split("=") for item in row.split(",")[1:]) for row in (aa,bb))
                for key in ("cold","hit","fill","tail","release"):
                    assert a[key]==b[key]
                assert int(a["submit"])==int(a["claim"])==int(a["busy"])+int(a["ready"])
                if field == "AHEAD":
                    assert a["submit"]==b["submit"]
                else:
                    assert int(a["submit"])==int(b["serial"]) and b["submit"]=="0"
                    assert int(a["release"])==12*int(a["cold"])
            expected = (3420, 630, 675, 450) if field == "AHEAD" else (2508, 462, 495, 330)
            assert tuple(int(row.split(",submit=")[1].split(",")[0]) for row in x) == expected
            print("\n".join(x+y))
    for a, b, io, physical in zip(ahead.rows(active, "MODEL"), ahead.rows(serial, "MODEL"),
                                  ahead.rows(active, "IO"), phases, strict=True):
        i, elapsed, wait, _ = map(int, a.split(",")[1:])
        _, control, baseline_wait, _ = map(int, b.split(",")[1:])
        _, _, hits, hit_bytes = map(int, io.split(",")[-4:])
        calls = physical["sd_calls"] + physical["resident_expert"]["hits"] - hits
        size = physical["sd_bytes"] + physical["resident_expert"]["hit_bytes"] - hit_bytes
        assert baseline_wait>wait and control>elapsed
        print(f"phase {i}: SD stages/bytes {calls}/{size}; modeled active/serial wall "
              f"{elapsed}/{control}, exposed SD {wait}/{baseline_wait}")
    edges = ahead.rows(active, "DOWN_EDGE")
    assert {int(r.split(",")[1]) for r in edges}=={37,53}
    print("\n".join(edges+ahead.rows(active, "OUTPUT")))
    print(fault.splitlines()[-1])


if __name__ == "__main__":
    main()

# Author · packed-lowering · Codex GPT-6 · 01a2c091-1523-7861-bdc8-8104ecd2c174 · trial-r79
