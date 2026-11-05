// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <algorithm>

inline void require(bool ok, const char* why, uint64_t tick) {
    if (!ok) { std::cerr << "FAIL cycle=" << tick << " " << why << '\n'; std::exit(1); }
}
// Independent software model: timestamps for duration; integer sums for banks.
// Inputs are sampled before the rising edge; outputs are checked after it.
struct Scoreboard {
    uint64_t tick=0, start[3]={}, runlen[3]={}, maxage[3]={};
    std::array<uint64_t,77> value{}, total{};
    std::array<bool,77> overflow{};
    bool active=false,valid=false,partial=false,censored=false,overlap=false;
    bool censorwait[2]={}, prevbusy=false,preverror=false,operation=false,incomplete=false;
    uint16_t seq=0;
    unsigned clip=0,width,agewidth;
    explicit Scoreboard(unsigned w=32,unsigned a=16):width(w),agewidth(a) {}
    template<class D> void step(D& d) {
        ++tick;
        const uint32_t f=d.flags;
        auto bit=[&](unsigned n){return (f>>n)&1;};
        const bool busy=bit(1), pending=d.pending!=0;
        const bool run[]={pending,bool(bit(4)&&busy),bool(bit(7)&&busy)};
        const uint64_t mask=(uint64_t(1)<<width)-1, limit=(uint64_t(1)<<agewidth)-1;
        if(d.reset || (d.arm&&!d.freeze)) {
            value.fill(0); overflow.fill(false); clip=0;
            for(int n=0;n<3;++n) {runlen[n]=maxage[n]=0; start[n]=tick+1;}
            active=!d.reset;valid=false; partial=!d.reset&&(pending||run[1]||run[2]||busy);
            censored=pending; overlap=false;
            censorwait[0]=!d.reset&&run[1];censorwait[1]=!d.reset&&run[2];
            preverror=bit(16);prevbusy=busy; operation=false;incomplete=busy;
            if(d.reset)seq=0;
        } else if(d.freeze) {
            if(active)++seq;
            active=false;valid=true;partial|=pending||run[1]||run[2]||busy||d.arm;
        } else if(active) {
            std::array<unsigned,77> delta{};
            for(int r=0;r<4;++r)for(int t=0;t<3;++t) {
                int n=r*3+t;bool o=(d.owned>>n)&1;
                delta[n]=o;delta[12+n]=((d.raw>>n)&1)&&!o;delta[24+n]=(d.done>>n)&1;
            }
            for(int t=0;t<3;++t) {
                delta[36+t]=(d.bytes_done>>(2*t))&3;
                delta[39+t]=bit(0)?delta[36+t]:0;
                delta[42+t*2]=((d.pending>>t)&1)&&((d.owned>>(6+t))&1);
                delta[43+t*2]=((d.pending>>t)&1)&&((d.owned>>(9+t))&1);
            }
            delta[48]=1;delta[49]=bit(0);delta[50]=busy;delta[51]=bit(0)&&busy;
            delta[52]=(d.raw&(1<<9))&&bit(2)&&!(d.owned&(1<<9));
            delta[53]=(d.raw&(1<<10))&&bit(3)&&!(d.owned&(1<<10));
            if(pending)overlap|=busy;
            const auto duration=std::min(limit,runlen[0]+1);
            if(pending&&(d.done&7)&&!censored&&overlap) {
                unsigned bin=0;while(bin<7&&duration>(uint64_t(2)<<bin))++bin;
                delta[54+bin]=1;maxage[0]=std::max(maxage[0],duration);
            }
            delta[62]=run[1];delta[63]=bit(5)&&busy;delta[64]=bit(6)&&busy;
            delta[65]=run[2];delta[66]=bit(8)&&busy;delta[67]=bit(9)&&busy;
            for(int k=0;k<3;++k)delta[68+k]=(d.pending&1)&&(d.owned&1)&&bit(10+k);
            for(int k=0;k<4;++k)delta[71+k]=bit(13+k);
            delta[74]=bit(16)&&!preverror;
            delta[75]=bit(17);
            delta[76]=prevbusy&&!busy&&operation&&!incomplete&&!bit(18)&&!bit(16);
            for(int n=0;n<77;++n) {
                uint64_t next=value[n]+delta[n];
                overflow[n]=overflow[n]||next>mask;value[n]=next&mask;total[n]+=delta[n];
            }
            for(int n=0;n<3;++n) {
                if(run[n]) {
                    if(!runlen[n]) start[n]=tick;
                    uint64_t elapsed=tick-start[n]+1;
                    if(elapsed>limit)clip|=1<<n;
                    runlen[n]=std::min(limit,elapsed);
                    if(n&&!censorwait[n-1])maxage[n]=std::max(maxage[n],runlen[n]);
                } else {runlen[n]=0;if(n)censorwait[n-1]=false;}
            }
            if(!pending || (d.done&7)) {
                if(d.done&7)runlen[0]=0;
                overlap=false;censored=false;
            }
            if(bit(17)) {operation=true;incomplete=busy||bit(16)||bit(18);}
            if(bit(18)||bit(16))incomplete=true;
            if(prevbusy&&!busy)operation=false;
            prevbusy=busy;preverror=bit(16);
        }
    }
    template<class D> void check(D& d) {
        for(int n=0;n<77;++n) {
            if(d.bank[n]!=value[n]) {
                std::cerr<<"counter="<<n<<" expected="<<value[n]<<" actual="<<d.bank[n]<<'\n';
                require(false,"counter scoreboard",tick);
            }
            require(bool((d.overflow[n/32]>>(n%32))&1)==overflow[n],"overflow scoreboard",tick);
        }
        for(int n=0;n<3;++n) {
            require((d.ages[n]&65535)==runlen[n],"running age",tick);
            require((d.ages[n]>>16)==maxage[n],"maximum age",tick);
        }
        require(d.clipped==clip,"clipping",tick);
        require(d.active==active&&d.valid==valid&&d.partial==partial&&d.sequence_id==seq,"capture metadata",tick);
        uint32_t indexed=0;
        if(d.index<77)indexed=value[d.index];
        else if(d.index<80)indexed=runlen[d.index-77]|(maxage[d.index-77]<<16);
        else if(d.index<83) {
            for(unsigned b=0;b<32&&32*(d.index-80)+b<77;++b)
                indexed|=uint32_t(overflow[32*(d.index-80)+b])<<b;
        } else if(d.index==83)indexed=seq|(active<<17)|(valid<<18)|(partial<<19)|(clip<<20);
        else if(d.index==84)indexed=7;
        else if(d.index==85)indexed=100000000;
        require(d.data==indexed,"indexed readout",tick);
    }
};
