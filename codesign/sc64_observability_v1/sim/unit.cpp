// SPDX-License-Identifier: GPL-3.0-or-later
#include "Vunit_top.h"
#include "verilated.h"
#include "scoreboard.h"
#include <random>
int main(int argc,char** argv) {
    Verilated::commandArgs(argc,argv);Vunit_top d;Scoreboard ref(4,4);
    auto tick=[&]{d.clk=0;d.eval();ref.step(d);d.clk=1;d.eval();ref.check(d);d.clk=0;d.eval();};
    auto clear=[&]{d.raw=d.owned=d.done=d.bytes_done=d.pending=d.flags=0;d.arm=d.freeze=d.reset=0;};
    clear();d.reset=1;tick();clear();d.arm=1;tick();clear();
    // This reduced-width instance forces carries/clipping quickly. It does not
    // replace the still-missing production-width histogram-boundary suite.
    for(int length:{1,2,3,4,5,8,9,16,17,129}) {
        for(int j=0;j<length;++j){d.pending=1;d.flags=3;d.done=j==length-1?1:0;tick();}
        clear();tick();
    }
    require(ref.clip&1,"age clip boundary not reached",ref.tick);
    d.raw=0xfff;d.owned=0xfff;d.done=0xfff;d.bytes_done=0x2a;d.flags=0x1ffff;
    for(int j=0;j<100;++j)tick();
    require(ref.overflow[36]&&ref.overflow[48],"+2 and +1 carry boundaries",ref.tick);
    clear();d.freeze=1;tick();auto saved=ref.value;
    d.raw=0xfff;d.flags=0x7ffff;for(int j=0;j<20;++j)tick();
    require(saved==ref.value,"freeze stability",ref.tick);
    clear();d.pending=1;d.flags=3;d.arm=1;tick();d.arm=0;
    for(int j=0;j<10;++j)tick();d.done=1;tick();
    require(ref.value[54]==0,"arm crossing request must be censored",ref.tick);
    clear();d.arm=d.freeze=1;tick();require(!d.active&&d.partial,"freeze dominates arm",ref.tick);
    // Random event-level accounting, including SD errors/stops and capture commands.
    std::mt19937 rng(38);
    for(int j=0;j<10000;++j) {
        clear();d.raw=rng()&4095;d.owned=rng()&4095;d.done=d.owned&(rng()&4095);
        d.bytes_done=(rng()%3)|((rng()%3)<<2)|((rng()%3)<<4);
        d.pending=rng()&7;d.flags=rng()&0x7ffff;d.arm=rng()%97==0;d.freeze=rng()%89==0;
        tick();
    }
    std::cout<<"PASS counter unit cycles="<<ref.tick<<" carry=4bit age=4bit freeze/arm/censor/error\n";
}
