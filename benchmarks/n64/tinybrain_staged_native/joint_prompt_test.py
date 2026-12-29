"""Replay admitted b10 routes through both emitted readers and check native STOP."""

import argparse
from pathlib import Path

import joint_carry_test as checks
import joint_carry_v8 as carry
import joint_fill_test as fill_checks
import joint_fill_v8 as fill
import joint_guest_build as guest
from joint_guest_test import compile_run, emitted_sd
from joint_placement_test import b10, check, lines
import joint_prompt_v8 as prompt
from resident_frequency_build import edit


def check_stop(native):
    start = native.index("static int decode_workload(")
    loop = native[start:native.index("\n}", start)+2]
    compile_run(prompt.constants(prompt.B10)+"""
#include <assert.h>
#include "tinybrain.h"
static unsigned calls, stop_at, stop_id, boundary;
int tb_step(int input) {
    assert(input==2);
    return ++calls==stop_at ? (int)stop_id : 2;
}
static void sample(unsigned point) {
    assert(point==calls+2);
    boundary=point;
}
"""+loop+"""
int main(void) {
    int tokens[JP_STEP_CAP];
    for (unsigned id=1;id<=7;id+=6) {
        stop_id=id;
        for (stop_at=0;stop_at<=JP_STEP_CAP+1;stop_at++) {
            unsigned steps=0, expected=stop_at>JP_STEP_CAP ? JP_STEP_CAP : stop_at;
            calls=boundary=0;
            assert(decode_workload(stop_at ? 2 : (int)id,tokens,&steps,sample)==0);
            assert(calls==expected && steps==expected);
            assert(boundary==(steps ? steps+2 : 0));
            if (steps) assert(tokens[steps-1]==(stop_at>JP_STEP_CAP ? 2 : (int)id));
        }
    }
}
""")
    print("b10 emitted native loop: prefill STOP, earlier STOP, final STOP and cap verified")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    guest.options(p)
    for name in ("fixed", "primary", "b10-routes", "b10-score"):
        p.add_argument("--"+name, type=Path, required=True)
    args = p.parse_args()
    assert args.placement and args.carry_actions and args.fill_mode=="early" and args.fill_schedule
    cfg = guest.configuration(args)
    feed, phases = b10(args.b10_routes, args.b10_score)
    unit = guest.build.HERE/"native.c"
    native = guest.variant(unit, guest.build.source(unit), **cfg)
    schedule = fill.load(args.fill_schedule)

    def reader(arm, policy):
        prompt.check_selector(policy, arm)
        selected = carry.apply(native, carry.load(policy, args.carry_actions))
        return prompt.apply(fill.apply(selected, schedule, "early"), prompt.B10, arm)

    def run(source, fault=None):
        def instrument(mock):
            mock = edit(mock, "clocks[5][10]", "clocks[JP_PHASES+1][10]")
            return prompt.constants(prompt.B10)+fill_checks.fixture(
                mock, fill_on=True, phases=phases, fault=fault)
        return emitted_sd(source, feed, phases, fault=bool(fault), instrument=instrument)

    fixed, early = reader("fixed", args.fixed), reader("early", args.primary)
    check_stop(early)
    ref = run(fixed).split("SD_SUCCESS",1)[0].replace("TBJK,", "TBJP,")
    prefill, _ = check(ref, cfg["placement"], phases)
    candidate = run(early).split("SD_SUCCESS",1)[0].replace("TBJZ,", "TBJC,")
    for key, size in (("SD,", prefill[0][1]), ("PI,", prefill[0][3])):
        a, b = lines(ref,key), lines(candidate,key)
        assert a[:size]==b[:size] and a[size:]!=b[size:]
    print("prefill SD/PI request keys and addresses match, decode requests change")
    for arm, log in (("fixed", ref), ("early", candidate)):
        base = arm=="fixed"
        replacements, io = checks.check_carry(log, base, cfg["placement"], phases, ref)
        assert checks.identities(log)==checks.identities(ref)
        assert lines(log,"IO,")[0]==lines(ref,"IO,")[0]
        posts = fill_checks.fill_rows(log, True, phases, io)
        assert replacements==(0 if base else 50) and posts==26*replacements
        checks.summarize("b10", arm, log, replacements, io)
    for fault in ("sd","key","pi"):
        log=run(early, fault)
        assert ("replacement final PI fault retained custody" if fault=="pi"
                else "replacement async fault retained ticket and slot") in log
        print("b10",fault,"fault custody passed")


if __name__ == "__main__":
    main()

# Author · packed-lowering · Codex GPT-6 · session ID unavailable · trial-r79
