// SPDX-License-Identifier: GPL-3.0-or-later
#include "Vobserved_path.h"
#include "verilated.h"
#include "scoreboard.h"
#include <random>

int main(int argc,char** argv) {
    Verilated::commandArgs(argc,argv);
    unsigned seed=argc>1?std::stoul(argv[1]):1;
    uint64_t cycles=argc>2?std::stoull(argv[2]):1000000;
    Vobserved_path d;Scoreboard ref;std::mt19937 rng(seed);
    unsigned period=24,words=64,offset=0,phase=0;
    uint64_t transitions=0,pioutputs=0;bool lastoe=false;
    for(uint64_t c=0;c<cycles;++c) {
        unsigned p=c%4096;
        if(p==0){period=16+rng()%33;words=16+rng()%96;offset=(rng()%32768)*2;phase=rng()%4;}
        d.clk=0;d.reset=c<16;d.arm=c==24;d.freeze=c==cycles-32;
        d.index=c%86;
        d.sd_start=p==64 && phase!=1;d.usb_start=p==64 && phase!=0;
        d.stop_dma=p==4000;d.direction=(c/4096)%4!=3;d.swap_bytes=(c/4096)%2;
        // Alternate SD destinations: SDRAM, BRAM, flash. USB exercises each too.
        unsigned target=(c/4096)%3;
        d.dma_address=(target==0?0:target==1?0x5000000:0x4000000)+offset+(rng()&1);
        d.dma_length=511+(c/4096)%3;
        d.sd_fill=!(rng()%11==0);d.usb_fill=!(rng()%13==0);
        d.cfg_request=(p>=900&&p<940);d.cfg_write=(c/4096)&1;
        d.cfg_address=(target==0?0:target==1?0x5000000:0x4000000)+0x420;
        d.aleh=1;d.alel=0;d.rd=1;d.wr=1;d.ad_in=0;
        // HIGH -> LOW -> VALID and active-low read strobes, allowing synchronizers.
        const unsigned begin=300;
        if(p>=begin&&p<begin+10){d.aleh=1;d.alel=1;d.ad_in=(phase==3?0x1ffe:0x1000);}
        else if(p>=begin+10&&p<begin+20){d.aleh=0;d.alel=1;d.ad_in=offset;}
        else if(p>=begin+20&&p<std::min(3900u,begin+40+words*period)) {
            d.aleh=0;d.alel=0;
            if(p>=begin+40)d.rd=((p-begin-40)%period)>=period/2;
        }
        d.eval();if(c>=16)require(d.trace_equal,"differential trace before rising edge",c);
        ref.step(d);
        d.clk=1;d.eval();if(c>=16)require(d.trace_equal,"differential trace after rising edge",c);
        ref.check(d);
        if(d.pi_oe&&!lastoe)++pioutputs;
        lastoe=d.pi_oe;
        d.clk=0;d.eval();if(c>=16)require(d.trace_equal,"differential trace after falling edge",c);
        if(c>=16)++transitions;
    }
    require(pioutputs>100,"PI driver produced too few output phases",cycles);
    require(ref.total[24]>100,"no PI SDRAM completions",cycles);
    require(ref.total[33]>0&&ref.total[34]>0&&ref.total[35]>0,"SD target coverage",cycles);
    require(ref.total[30]>0&&ref.total[31]>0&&ref.total[32]>0,"USB target coverage",cycles);
    require(ref.total[51]>0&&ref.total[52]>0,"PI/SD overlap and gating coverage",cycles);
    require(ref.total[36]>0&&ref.total[38]>0,"SD byte coverage",cycles);
    std::cout<<"PASS seed="<<seed<<" cycles="<<cycles<<" compared_phases="<<transitions*3
        <<" pi_output_phases="<<pioutputs<<" pi_sdram_transactions="<<ref.total[24]
        <<" sd_sdram_transactions="<<ref.total[33]<<" usb_sdram_transactions="<<ref.total[30]
        <<" overlap="<<ref.total[51]<<" gated="<<ref.total[52]<<" counters_checked=77 ages_checked=6\n";
    std::cout<<"TOTAL";for(auto v:ref.total)std::cout<<' '<<v;std::cout<<'\n';
}
