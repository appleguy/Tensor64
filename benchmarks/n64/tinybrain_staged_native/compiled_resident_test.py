"""Run the production emitted controller with the checked and flipped Tick tie bit."""

from pathlib import Path
import re
import subprocess
import sys
import tempfile

import build
from compiled_resident_build import compile_policy, variant
from compiled_resident_receipt import GATE_LBA, decode_wave, validate
from live_resident_test import HARNESS, LOOKUP, mock_source
from mixed_build import deployed_lookup
from producer_compile import render_policy
from resident_attention_build import check_lookup, configure, edit
from test_live_resident_receipt import fixture

BASE = 0x10100800
HERE = Path(__file__).resolve().parent


def run(source, *, prefer_carry, lookup):
    controller = source[source.index("#ifndef T64_V8_IMAGE_C_H"):source.index(
        "#ifdef TB_PACKED_EXECUTOR", source.index("static inline int v8_image_c_finish("))]
    wrapper = source[source.index("extern bool lr_gate_source("):
                     source.index("extern bool __real_tb_pk_project(")]
    test = mock_source().replace('#include "v8_image_c.h"',
                                 "#define V8C_ENABLE_PACKED\n" + controller)
    test += '\n#undef ctx\n#include "v8_live_bind.h"\n' + lookup + LOOKUP
    test += """
static uint32_t mock_sp=1;
#define SP_STATUS (&mock_sp)
#define SP_STATUS_HALTED 1u
#define SP_STATUS_DMA_BUSY 2u
#define SP_STATUS_DMA_FULL 4u
#define debugf printf
static struct {unsigned calls,batches;} current;
""" + wrapper
    harness = edit(HARNESS, "    wave(&seed,2,false);\n    wave(&keep,2,true);\n    wave(&replace,3,false);",
                   f"""    rh.phase=1;
    wave(&seed,2,false);
    rh.phase=2;
    wave(&keep,{2 if prefer_carry else 0},{str(prefer_carry).lower()});
    uint32_t expected_lba;
    assert(lr_gate_source(0,{2 if prefer_carry else 0},&expected_lba));
    assert(cart_lba==expected_lba);
    printf("Tied choice cart payload sector=%u\\n",(unsigned)cart_lba);
    rh.phase=3;
    wave(&replace,3,false);""")
    harness = edit(harness, "lr_fills==2 && lr_hits==1 && lr_replaced==1",
                   "lr_fills==2 && lr_hits==1 && lr_replaced==1" if prefer_carry else
                   "lr_fills==3 && lr_hits==0 && lr_replaced==2")
    harness = edit(harness, "    reset_mock(NORMAL);\n    assert(!v8_image_c_begin(&controller));",
                   "    cr_report(3);\n    reset_mock(NORMAL);\n    assert(!v8_image_c_begin(&controller));")
    harness = edit(harness, "        fault=PI_ERROR;", "        rh.phase=4;\n        fault=PI_ERROR;")
    harness = edit(harness, "    puts(\"Emitted ordinary controller:",
                   "    assert(!cr_records[3][0].action);\n    puts(\"Emitted ordinary controller:")
    harness = edit(harness, "fill, hit, eviction and retained PI fault",
                   "joined residency decisions and retained PI fault")
    test += harness
    with tempfile.TemporaryDirectory(prefix="compiled-resident-", dir="/Volumes/sNVM/agent-work") as folder:
        exe = str(Path(folder) / "reader")
        subprocess.run(["cc", "-std=gnu11", "-Wall", "-Wextra", "-Werror", "-Wno-unused-function",
                        "-Dv8x_execute=__real_v8x_execute", "-I", str(build.CORE),
                        str(build.CORE / "v8_executor.c"), str(build.CORE / "v8_live_bind.c"),
                        "-x", "c", "-", "-o", exe], input=test, text=True, check=True)
        return subprocess.check_output([exe], text=True)


def test_physical_decoder():
    # Synthetic wire construction over the published TBLC validation fixture.
    # Use unequal hit counts to exercise per-phase accounting with ambiguous bounds.
    rows = fixture(hits=13).replace("TBLC,", "TBLJ,").replace("tblc28", "tblj28").splitlines()
    waves = []
    previous = [(24, 0)] * 12
    for i, hits in enumerate((0, 5, 4, 4), 1):
        for layer, lbas in enumerate(GATE_LBA):
            old, old_lba = previous[layer]
            keep = layer < hits
            selected = old if keep else (4 if old == 0 else 0)
            fan = ["0"] * 24
            count = "n" if i == 1 and layer < 11 else "1"
            for expert in range(selected, selected+4):
                fan[expert] = count
            lba = lbas[selected]
            action = 1 if i == 1 else 2 if keep else 3
            waves.append(f"TBLJ,WAVE,i={i},l={layer},old={old},old_lba={old_lba},"
                         f"e={selected},lba={lba},a={action},fan={''.join(fan)}")
            previous[layer] = selected, lba
    rows[-4:-4] = waves
    result = validate(rows)
    assert len(result["waves"]) == 48 and result["ids"]["stop"] == 1
    assert [p["live_hits"] for p in result["phases"][1:]] == [0, 5, 4, 4]
    for p, hits in zip(result["phases"][2:], (5, 4, 4), strict=True):
        assert p["sd_calls"] == p["calls"] - 692 - hits
        assert p["sd_bytes"] == p["pi_bytes"] - 32305664 - 28672 * hits
    raw = "\n".join(rows)
    for bad in (raw.replace(waves[0] + "\n", ""),
                raw.replace("old=24,old_lba=0", "old=0,old_lba=0", 1),
                raw.replace("a=2,fan=", "a=3,fan=", 1),
                raw.replace("release=1", "release=0"),
                raw.replace("drain=1", "drain=0"), raw.replace("hits=13", "hits=14", 1)):
        assert bad != raw
        try:
            validate(bad)
        except ValueError:
            continue
        raise AssertionError("inconsistent physical receipt accepted")
    print("Synthetic physical envelopes: 48 witnesses, exact per-phase SD, malformed receipts rejected.")


def main():
    production = subprocess.check_output(
        [sys.executable, "-B", str(HERE / "compiled_resident_build.py"),
         "emit", "--candidate-cart-base", hex(BASE)], text=True)
    configure("all")
    check_lookup()
    pin = (build.HERE / "producer_policy.inc").read_text()
    assert compile_policy() == pin == render_policy(True)
    native = build.HERE / "native.c"
    alternate = variant(native, build.source(native), base=BASE, policy=render_policy(False))
    assert edit(production, pin, render_policy(False)) == alternate
    lookup = deployed_lookup()
    manifest = (build.HERE / "producer_manifest.inc").read_text()
    sections = re.findall(r"^    \{ ([\d,u ]+) \},$", manifest, re.M)
    assert GATE_LBA == tuple(tuple(map(int, re.findall(r"(\d+)u", row))) for row in sections)
    lbas = GATE_LBA[0]
    for prefer_carry, source in ((True, production), (False, alternate)):
        output = run(source, prefer_carry=prefer_carry, lookup=lookup)
        print(output, end="")
        carry = (24, 0)
        rows = [line for line in output.splitlines() if line.startswith("TBLJ,WAVE,")]
        expected = ("fill", "reuse" if prefer_carry else "replace", "replace")
        for i, (row, action) in enumerate(zip(rows, expected, strict=True), 1):
            witness = decode_wave(row, phase=i, layer=0, prior=carry, positions=1,
                                  lbas=lbas, prefer_carry=prefer_carry)
            assert witness["action"] == action
            carry = witness["expert"], witness["lba"]
        try:
            decode_wave(rows[1].replace("old=2,", "old=1,"), phase=2, layer=0,
                        prior=(2, lbas[2]), positions=1, lbas=lbas, prefer_carry=prefer_carry)
        except ValueError:
            pass
        else:
            raise AssertionError("incorrect prior carry accepted")
    test_physical_decoder()
    print("Matched production and counterfactual: only the generated chooser differs.")


if __name__ == "__main__":
    main()

# Author · packed-lowering · Codex GPT-6 · 01a2c091-1523-7861-bdc8-8104ecd2c174 · trial-r79
